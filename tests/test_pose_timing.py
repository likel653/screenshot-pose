"""Exclusive stage time, diagnostics isolation and safe offline reports."""
import sys,json,unittest
from pathlib import Path
from types import SimpleNamespace as NS
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'screenshot_pose'))
import pose_timing as pt
import performance_page as page


class TestTiming(unittest.TestCase):
    def setUp(self):
        self.s=NS(target=NS(name='Rig </b><script>bad()</script>'),keyframe=False,performance_log='')
        self.ctx=NS(scene=NS(frame_current=12))

    def test_nested_calls(self):
        timer=pt.Timer(iter([0,1,3,11,15,20]).__next__)
        timer.call('body',timer.call,'scene',lambda:None)
        log=timer.finish(self.s,12,False,{})
        rows={r['key']:r for r in log['rows']}
        self.assertEqual(rows['body']['ms'],6e-6)
        self.assertEqual(rows['scene']['ms'],8e-6)
        self.assertEqual(rows['other']['ms'],6e-6)
        self.assertEqual(log['scene_sources'][0]['calls'],1)

    def test_batch_counts_are_per_application(self):
        @pt.profile
        def run(ctx,s):
            pt.call('scene',lambda:None)
            if not s.keyframe:
                pt.record_batch(36,False)
                pt.record_batch(18,False)
                pt.record_batch(0,True)
            return {}
        run(self.ctx,self.s)
        self.s.keyframe=True
        run(self.ctx,self.s)
        new,old=pt.history(self.s)
        note=lambda r:next(item['note'] for item in r['rows'] if item['key']=='scene')
        self.assertIn('省去 54 次',note(old))
        self.assertIn('回退 1 组',note(old))
        self.assertNotIn('合并',note(new))
        self.assertEqual(old['updates'],1)

    def test_error_isolation(self):
        @pt.profile
        def fail(ctx,s):
            return pt.call('body',int,'not a number')
        with self.assertRaises(ValueError):
            fail(self.ctx,self.s)
        self.assertIsNone(pt._ACTIVE.get())
        log=pt.history(self.s)[0]
        self.assertTrue(log['error'])
        self.assertEqual(next(r for r in log['rows'] if r['key']=='body')['state'],'异常')

    def test_history_and_escaping(self):
        @pt.profile
        def ok(ctx,s):
            pt.observe({'image':{'path':'private/shot.png'}})
            return {'hidden_arm':{}}
        self.s.performance_log='broken'
        for i in range(7):
            self.ctx.scene.frame_current=i
            self.assertEqual(ok(self.ctx,self.s),{'hidden_arm':{}})
        logs=pt.history(self.s)
        self.assertEqual([x['frame'] for x in logs],[6,5,4,3,2])
        html=page.render(logs)
        self.assertNotIn('private/',html)
        self.assertNotIn('<script>',html)
        self.assertIn('&lt;script&gt;',html)
        self.assertEqual(html.count('<section id='),5)

    def test_adoption_and_skip(self):
        audit={'fingers':{'hands':{'R':{'anatomy':{'accepted':['thumb']}}}}}
        self.assertEqual(pt.describe('anatomy',{'calls':1},self.s,audit,{},'')[0],'采用')
        self.s.hand_anatomy=False
        self.assertEqual(pt.describe('anatomy',{},self.s,{}, {},''),('跳过','功能已关闭'))
