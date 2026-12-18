"""Round 2 controlled FK families. Positive second coordinate points forward."""
# Upper / lower link axes in world space, for a left limb. Right reflects X.
ARMS={
 'down':((.28,0,-1),(.06,.28,-1)),
 'out':((1,.1,-.12),(1,.24,.04)),
 'wave':((.85,.18,-.5),(.12,.18,1)),
 'reach':((.29,1,-.08),(.05,1,.17)),
 'up':((.45,.14,1),(.08,.04,1)),
 'curl':((.35,.26,-1),(-.1,.52,1)),
 'high':((.9,.18,.8),(.9,.34,.85)),
 'front':((.36,.4,-.9),(-.18,1,.05)),
 'back':((.37,-.56,-1),(.18,-.15,-1)),
 'guard':((.28,.6,-.55),(-.28,.2,1)),
 'diag':((.68,.66,-.5),(.55,.8,-.29)),
 'chin':((.37,.62,-.68),(-.52,-.1,1)),
 'open':((.86,.28,-.83),(.74,.7,-.35)),
 'across':((.32,.35,-.9),(-1,.6,.25)),
 'salute':((.93,.27,.05),(-.65,.48,.9)),
}
LEGS={
 'rest':((.07,0,-1),(.02,-.06,-1)),
 'stride':((.09,.55,-1),(.05,.38,-1)),
 'trail':((.10,-.34,-1),(.1,-.81,-1)),
 'wide':((.47,.05,-1),(.37,-.12,-1)),
 'bend':((.27,.67,-1),(.11,-.42,-1)),
 'raised':((.22,1,-.19),(.14,-.31,-1)),
 'heel':((.15,.03,-1),(.1,-1,-.09)),
 'kick':((.25,1,.1),(.13,1,-.38)),
 'side':((.98,.15,-.72),(.96,-.26,-.83)),
 'seat':((.16,1,.02),(.08,-.10,-1)),
 'tuck':((.23,1,.55),(.15,-.7,-1)),
}
# Group before any prediction. All shots of each family stay in the same partition.
TRAIN=[
 ('stride','front','back','trail','stride'),
 ('lateral','out','out','wide','wide'),
 ('reach','reach','reach','rest','rest'),
 ('signal','wave','down','rest','wide'),
 ('stretch','high','high','rest','rest'),
 ('turn','across','open','stride','trail'),
 ('knees','front','front','bend','bend'),
 ('boxing','guard','guard','bend','trail'),
 ('stride_up','up','back','trail','raised'),
 ('lean','diag','diag','stride','trail'),
 ('spread','open','open','wide','wide'),
 ('biceps','curl','curl','rest','rest'),
 ('lift','out','open','rest','side'),
 ('point','reach','down','stride','rest'),
 ('sit','down','front','seat','seat'),
 ('fold','across','down','rest','stride'),
 ('stop','wave','wave','bend','bend'),
 ('carry','front','down','raised','rest')]
HOLD=[
 ('sprint','back','guard','raised','trail'),
 ('salute','salute','down','wide','rest'),
 ('kick','open','back','rest','kick'),
 ('ponder','chin','across','seat','seat'),
 ('balance','high','out','heel','rest'),
 ('crouch','reach','front','tuck','bend'),
 ('overhead','up','up','wide','wide')]


def apply_pose(addon,rig,mapping,key,variant):
    import numpy as np
    import math
    from mathutils import Vector
    name,left,right,leg_l,leg_r=key
    rng=np.random.default_rng([731,variant,*name.encode()])
    for side,sign,arm,leg in [('L',1,left,leg_l),('R',-1,right,leg_r)]:
        for roles,axes in [(('upper_arm','forearm','hand'),ARMS[arm]),(('thigh','shin','foot'),LEGS[leg])]:
            bones=[rig.pose.bones[mapping[role+'.'+side]] for role in roles]
            for j,(x,f,z) in enumerate(axes):
                axis=np.array([sign*x,-f,z],float)
                if variant:axis+=rng.normal(0,.08,3)
                addon.projection_fit._aim_link(rig,bones[j],bones[j+1],Vector(axis))
            if roles[-1]=='foot':
                # Keep planted soles closer to neutral while changing shin direction.
                addon.orientation._absolute(rig,bones[2],bones[2].bone.matrix_local.to_quaternion())
