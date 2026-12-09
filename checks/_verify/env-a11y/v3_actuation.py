"""Verifier: independent mocked-adb check of UP actuation semantics. No device, no adb binary."""
import os, sys, json
UP='/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/upstream/MobileAgent/Mobile-Agent-v3.5/android_world_v3.5'
sys.dont_write_bytecode=True; sys.path.insert(0,UP)
import android_world
assert os.path.realpath(android_world.__file__).startswith(os.path.realpath(UP)+os.sep)
from android_env.proto import adb_pb2
from android_world.env import actuation, adb_utils, interface, representation_utils as ru
from android_world.env import json_action as env_ja
from android_world.agents import new_json_action as nja

log=[]
class FakeEnv:
    """Records every AdbRequest that would be sent; never touches adb."""
    def execute_adb_call(self, req):
        kind=req.WhichOneof('command')
        if kind=='generic': log.append(('generic',list(req.generic.args),req.timeout_sec))
        elif kind=='tap': log.append(('tap',req.tap.x,req.tap.y))
        elif kind=='input_text': log.append(('input_text',req.input_text.text))
        elif kind=='press_button': log.append(('press_button',adb_pb2.AdbRequest.PressButton.Button.Name(req.press_button.button)))
        elif kind=='start_activity': log.append(('start_activity',req.start_activity.full_activity,req.timeout_sec))
        else: log.append((kind,))
        return adb_pb2.AdbResponse(status=adb_pb2.AdbResponse.Status.OK)
env=FakeEnv()
sleeps=[]
actuation.time.sleep=lambda s: (sleeps.append(s), log.append(('sleep',s)))[0]
def run(title, action, elems=(), size=(1080,2400)):
    log.clear(); sleeps.clear()
    try:
        actuation.execute_adb_action(action, list(elems), size, env); err=None
    except Exception as e: err=repr(e)
    print(f'{title}\n    calls={log}\n    err={err}')
A=nja.JSONAction
el=[ru.UIElement(bbox_pixels=ru.BoundingBox(100,300,1000,1400)), ru.UIElement(bbox_pixels=ru.BoundingBox(0,1080,200,2600))]
run('click xy', A(action_type='click',x=540,y=1200))
run('click float xy', A(action_type='click',x=540.7,y=1200.9))
run('long_press xy', A(action_type='long_press',x=10,y=20))
run('click neither', A(action_type='click'))
run('click x=0,y=0', A(action_type='click',x=0,y=0))
run('input_text text only', A(action_type='input_text',text='hello world'))
run('input_text with xy', A(action_type='input_text',text='hi',x=5,y=6))
run('input_text with x=0,y=0', A(action_type='input_text',text='hi',x=0,y=0))
run('input_text with index 0', A(action_type='input_text',text='hi',index=0), el)
run('input_text empty', A(action_type='input_text',text='',x=5,y=6))
run('input_text multi-line', A(action_type='input_text',text='a b\nc'))
run('input_text non-ascii', A(action_type='input_text',text='café 한글 naïve — x'))
run('input_text special', A(action_type='input_text',text='50% $5 (a) it\'s "q" a&b %s'))
for d in ['down','up','left','right','bogus']:
    run('scroll '+d, A(action_type='scroll',direction=d))
run('scroll down index=0 (elem0 = 100..300 x 1000..1400)', A(action_type='scroll',direction='down',index=0), el)
run('scroll down index=1 (elem1 clipped)', A(action_type='scroll',direction='down',index=1), el)
run('swipe list', A(action_type='swipe',direction=[540,1680,540,720]))
run('swipe word', A(action_type='swipe',direction='up'))
run('open_app notes', A(action_type='open_app',app_name='notes'))
run('open_app contacts', A(action_type='open_app',app_name='contacts'))
run('open_app Settings (capitalised)', A(action_type='open_app',app_name='Settings'))
run('open_app Contacts (capitalised)', A(action_type='open_app',app_name='Contacts'))
run('open_app empty', A(action_type='open_app',app_name=''))
run('wait', A(action_type='wait'))
run('navigate_back', A(action_type='navigate_back'))
run('navigate_home', A(action_type='navigate_home'))
run('keyboard_enter', A(action_type='keyboard_enter'))
run('answer via actuation', A(action_type='answer',text='x'))
run('status via actuation', A(action_type='status',goal_status='complete'))
print('\n== JSONAction constraints')
for kw in [dict(action_type='click',index=1,x=3,y=4), dict(action_type='swipe',direction=[1,2,3,4]), dict(action_type='input_text',text=123), dict(action_type='press_keyboard',keycode='KEYCODE_DEL'), dict(action_type='double_tap',x=1,y=2), dict(action_type='bogus')]:
    for cls,nm in ((nja.JSONAction,'new_json_action'),(env_ja.JSONAction,'env.json_action')):
        try: print(' ',nm,kw,'->',cls(**kw))
        except Exception as e: print(' ',nm,kw,'-> RAISES',repr(e))
print('\n== text formatting')
for t in ['café','한글','naïve','—','😀','a*b','~x','%s','a%sb']:
    print('  ',repr(t),'->',repr(adb_utils._adb_text_format(t)))
print('\n== app resolution')
from android_world.agents import mobile_agent_v3_agent as m
names=[a.split(':')[0] for a in m.ALL_APPS]
print('  ALL_APPS n=',len(names), 'unresolved:',[n for n in names if n not in adb_utils._DEFAULT_URIS and adb_utils.get_adb_activity(n) is None])
for n in ['notes','note','sms','messages','phone','calendar','gallery','browser','email','music','draw','expense','recipe','audio','recorder','file manager','wallet','watch','scanner','ttyl','igloo','google','maps','photos','youtube','gmail','keep notes','drive','tasks.org','Simple Calendar Pro','settingsXYZ','chrome browser','open tracks','activity tracker','retro','simple draw','clipper','android world','miniwob','camera app','','  settings ']:
    print('  %-22r default_uri=%-5s activity=%s'%(n, n in adb_utils._DEFAULT_URIS, adb_utils.get_adb_activity(n)))
print('\n== env.execute_action answer/status with fake controller')
class FakeController(FakeEnv): pass
e=interface.AsyncAndroidEnv(FakeController())
log.clear(); e.execute_action(A(action_type='answer',text='12, 34')); print('  answer -> cache',repr(e.interaction_cache),'calls',log)
log.clear(); e.execute_action(A(action_type='status',goal_status='complete')); print('  status -> calls',log)
log.clear(); e.execute_action(A(action_type='answer',text='')); print('  empty answer -> cache',repr(e.interaction_cache),'calls',log)
log.clear(); e.execute_action(A(action_type='answer',text='It\'s "5"; ok')); print('  quoted answer -> calls',log)
