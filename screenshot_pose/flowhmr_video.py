"""Import a single-person FlowHMR FBX directly into the video workflow."""

import importlib
import json
import math
from pathlib import Path
import time

import bpy
from bpy.props import StringProperty
from bpy.types import Operator
from bpy_extras.io_utils import ImportHelper

from . import animation_preview, finger_pose, flowhmr_arms, flowhmr_mapping
from . import pose_tools, retarget, video_review


def addon():
    return importlib.import_module(__package__)


class FlowHMRBake:
    def __init__(self, context, settings, path):
        video_review.guard()
        self.rig = rig = settings.target
        if not rig or rig.type != "ARMATURE":
            raise ValueError("请先指定目标角色骨架")
        if context.mode not in {"OBJECT", "POSE"} or not rig.visible_get():
            raise ValueError("请在物体或姿态模式显示目标骨架")
        if rig.library or (rig.animation_data and rig.animation_data.use_tweak_mode):
            raise ValueError("请使用可编辑的角色，并退出 NLA 条带编辑模式")
        if settings.candidate_state:
            raise ValueError("请先确认或取消姿势预览")
        self.scene = context.scene
        if not hasattr(self.scene, "blendcap_retarget_source_prefix"):
            raise ValueError("请先在 Blender 偏好设置中启用 BlendCap")
        try:
            self.engine = importlib.import_module("BlendCap.blendcap.retarget.bake_fk")
        except ImportError as error:
            raise ValueError("请启用已验证的本地 BlendCap 插件") from error
        self.path = Path(path).resolve()
        if self.path.suffix.lower() != ".fbx" or not self.path.is_file():
            raise ValueError("请选择 FlowHMR 导出的 FBX 文件")
        self.mapping = pose_tools.mapping_for(settings) if settings.mapping else retarget.auto_map(rig)
        self.slider = retarget.slider_fk_profile(rig)
        arps = all(self.mapping.get(f"{role}.{side}", "").startswith("c_")
                   for side in ("L", "R") for role in ("upper_arm", "forearm", "hand"))
        if not (self.slider or arps):
            raise ValueError("当前入口支持 ARP 和 MarieRose 式 IK/FK 滑块骨架")
        if not all(self.mapping.get(role, "") in rig.pose.bones for role in retarget.ROLE_KEYS):
            raise ValueError("请补齐目标角色的 17 个身体映射")
        self.settings = settings
        self.layer = context.view_layer
        self.selection = list(context.selected_objects)
        self.active = self.layer.objects.active
        self.pose_mode = context.mode == "POSE"
        self.started = False
        animation_preview.end(rig)
        self.snapshot = retarget.snapshot_pose(rig)
        self.tracks = {track.name: track.mute for track in rig.animation_data.nla_tracks} if rig.animation_data else {}
        self.frame = (self.scene.frame_current, self.scene.frame_subframe)
        self.frame_range = (self.scene.frame_start, self.scene.frame_end)
        self.restore_record = rig.get("sp_video_restore")
        self.fps = (self.scene.render.fps, self.scene.render.fps_base)
        self.destination = settings.video_start_frame
        self.skip_ref = settings.flowhmr_skip_reference
        self.move_root = settings.flowhmr_root_motion
        self.floor = settings.floor_height
        self.set_range = settings.video_set_range
        self.action = None
        self.finished = False
        self.imported = []
        self.data_before = [(data, set(data)) for data in (
            bpy.data.actions, bpy.data.armatures, bpy.data.meshes, bpy.data.materials, bpy.data.images)]
        self.generator = self.run()

    def cleanup_import(self):
        for obj in self.imported:
            bpy.data.objects.remove(obj, do_unlink=True)
        self.imported.clear()
        for collection, previous in self.data_before:
            for item in set(collection) - previous:
                if item != self.action and not item.users:
                    collection.remove(item)
        for obj in self.layer.objects:
            if obj.select_get(view_layer=self.layer):
                obj.select_set(False, view_layer=self.layer)
        for obj in self.selection:
            if obj.name in self.layer.objects:
                obj.select_set(True, view_layer=self.layer)
        self.layer.objects.active = self.active
        if self.pose_mode and bpy.context.view_layer == self.layer and bpy.context.mode == "OBJECT":
            bpy.ops.object.mode_set(mode="POSE")

    def rollback(self):
        if self.finished:
            return
        self.generator.close()
        retarget.restore_pose(self.rig, self.snapshot, update=False)
        animation = self.rig.animation_data
        if animation:
            for track in animation.nla_tracks:
                if track.name in self.tracks:
                    track.mute = self.tracks[track.name]
        self.scene.render.fps, self.scene.render.fps_base = self.fps
        self.scene.frame_start, self.scene.frame_end = self.frame_range
        if self.restore_record is not None:
            self.rig["sp_video_restore"] = self.restore_record
        elif "sp_video_restore" in self.rig:
            del self.rig["sp_video_restore"]
        self.scene.frame_set(self.frame[0], subframe=self.frame[1])
        self.action = None
        self.cleanup_import()
        self.finished = True

    def tick(self):
        if (bpy.context.scene != self.scene or bpy.context.view_layer != self.layer
                or self.settings.target != self.rig
                or (self.started and bpy.context.mode != "OBJECT")):
            raise ValueError("生成期间切换了场景、角色或编辑模式")
        try:
            next(self.generator)
            return True
        except StopIteration:
            return False

    def run(self):
        scene, rig = self.scene, self.rig
        if self.pose_mode:
            bpy.ops.object.mode_set(mode="OBJECT")
        self.started = True
        before = set(bpy.data.objects)
        try:
            scene.render.fps, scene.render.fps_base = 30, 1
            if bpy.ops.import_scene.fbx(filepath=str(self.path)) != {"FINISHED"}:
                raise ValueError("无法导入 FBX")
        finally:
            self.imported = list(set(bpy.data.objects) - before)
            scene.render.fps, scene.render.fps_base = self.fps
        sources = [obj for obj in self.imported if obj.type == "ARMATURE"]
        if len(sources) != 1 or not sources[0].animation_data or not sources[0].animation_data.action:
            raise ValueError("请选择带动画的单人 FlowHMR FBX")
        source = sources[0]
        for obj in self.imported:
            obj.hide_render = True
        required = {"Hips", "Spine", "Spine2", "Neck", "Head"}
        for prefix in ("Left", "Right"):
            required.update(prefix + part for part in ("Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot"))
            required.update(f"{prefix}Hand{finger.title()}{index}"
                            for finger in finger_pose.FINGERS for index in (1, 2, 3))
        if any(name not in source.pose.bones for name in required):
            raise ValueError("源骨架不完整，请在 FlowHMR 选择 FlowHMR FBX 预设")
        first, last = source.animation_data.action.frame_range
        start, end = math.ceil(first - .001), math.floor(last + .001)
        if self.skip_ref and start <= 0:
            start = 1
        if end < start:
            raise ValueError("FBX 没有可用动画帧")
        old = bpy.data.actions.get(self.snapshot["action"]) if self.snapshot["action"] else None
        if old:
            old.use_fake_user = True
        anim = rig.animation_data_create()
        anim.action = None
        for track in anim.nla_tracks:
            track.mute = True
        switches = retarget._fk_switches(rig, self.mapping)
        sliders = retarget.location_fk_switches(rig, self.mapping)
        for bone, key, value in switches:
            bone[key] = value
        for bone, index, value in sliders:
            bone.location[index] = value
        scene.frame_set(start)
        retarget._update(rig)
        if self.move_root or self.slider:
            def length(obj, names):
                a, b, c = (obj.matrix_world @ obj.data.bones[name].head_local for name in names)
                return (b-a).length + (c-b).length
            source_length = length(source, ("LeftUpLeg", "LeftLeg", "LeftFoot"))
            target_length = length(rig, [self.mapping[role + ".L"] for role in ("thigh", "shin", "foot")])
            if min(source_length, target_length) > .0001:
                source.scale *= target_length / source_length
                retarget._update(source)
        _, pairs = flowhmr_mapping.mapping_for(source, rig, retarget, finger_pose,
                                                self.move_root and not self.slider, self.mapping)
        self.settings.status = "FlowHMR · 正在重定向身体"
        yield
        for _ in self.engine._matrix_bake_pairs_iter(pairs, source, rig, start, end):
            self.action = anim.action
            yield
        self.action = anim.action
        if not self.action:
            raise RuntimeError("BlendCap 没有生成有效动作")
        for bone, key, value in switches:
            for frame in (start, end):
                bone[key] = value
                bone.keyframe_insert(f'["{key}"]', frame=frame, group=bone.name)
        for bone, index, value in sliders:
            for frame in (start, end):
                bone.location[index] = value
                bone.keyframe_insert("location", index=index, frame=frame, group=bone.name)
        floor = self.floor if self.slider else None
        frames = flowhmr_arms.bake_frames(scene, source, rig, self.mapping, start, end,
                                          floor=floor, root_motion=self.move_root)
        try:
            while True:
                try:
                    frame = next(frames)
                except StopIteration as result:
                    self.action["sp_flowhmr_retarget"] = json.dumps(result.value)
                    break
                self.settings.status = f"FlowHMR · 校准四肢和双手 {frame-start+1} / {end-start+1}"
                yield
        finally:
            frames.close()
        self.finish(start, end)

    def finish(self, start, end):
        scene, rig = self.scene, self.rig
        scale = self.fps[0] / self.fps[1] / 30
        switch_paths = retarget.location_switch_paths(rig, self.mapping)
        for curve in animation_preview.curves(self.action):
            discrete = curve.data_path in switch_paths or '"]["' in curve.data_path
            for point in curve.keyframe_points:
                point.co.x = self.destination + (point.co.x - start) * scale
                point.interpolation = "CONSTANT" if discrete else "LINEAR"
            curve.update()
        self.action.name = f"{rig.name} · FlowHMR · {self.path.stem}"
        self.action["sp_flowhmr_source"] = str(self.path)
        self.action.use_fake_user = True
        rig["sp_video_restore"] = json.dumps(dict(snapshot=self.snapshot, tracks=self.tracks))
        self.cleanup_import()
        last = max(self.destination, math.ceil(self.destination + (end - start + 1) * scale) - 1)
        if self.set_range:
            scene.frame_start = self.destination
            scene.frame_end = last
        scene.frame_set(self.destination)
        retarget._update(rig)
        self.settings.status = f"FlowHMR · 已生成动作，第 {self.destination}–{last} 帧"
        self.finished = True


class SP_OT_flowhmr_motion(Operator, ImportHelper):
    bl_idname = "screenshot_pose.flowhmr_motion"
    bl_label = "导入 FlowHMR FBX 并重定向"
    filename_ext = ".fbx"
    filter_glob: StringProperty(default="*.fbx", options={"HIDDEN"})

    def execute(self, context):
        a = addon()
        if a._JOB:
            self.report({"ERROR"}, "已有任务正在运行")
            return {"CANCELLED"}
        try:
            session = FlowHMRBake(context, context.scene.screenshot_pose, bpy.path.abspath(self.filepath))
            a._JOB = dict(tick=session.tick, cancel=session.rollback, scene=context.scene,
                          purpose="FlowHMR FBX 重定向", started=time.monotonic(), flowhmr_motion=True)
            if not bpy.app.timers.is_registered(a.poll_job):
                bpy.app.timers.register(a.poll_job, first_interval=.05)
            session.settings.status = "FlowHMR · 正在准备导入"
            a._redraw()
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


@bpy.app.handlers.persistent
def before_save(_dummy):
    a = addon()
    if a._JOB and a._JOB.get("flowhmr_motion"):
        scene = a._JOB["scene"]
        a.stop_job()
        scene.screenshot_pose.status = "保存前已撤回正在烘焙的 FlowHMR 动作"


OPERATORS = (SP_OT_flowhmr_motion,)
