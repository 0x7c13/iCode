from tests.foundation.sandbox import conftest as c, test_workflow_integration as t, test_write_control as w
import sys, os
c.PRELUDE=c.PRELUDE.replace('_argv, STATUS =',"""
from chrys.foundation.sandbox.process.file_helper import FileHelper, HelperGone
old = FileHelper.request
def log(self,m):
    try: return old(self,m)
    except HelperGone as exc:
        print('helper error',repr(exc),self.ready, self.pid, self.closed, file=sys.stderr)
        raise
FileHelper.request=log
_argv, STATUS =""")
original=c.Sandbox.run
def scenario(self,body,*args,**kwargs):
    body=body.replace('results["rollbacks"].append', 'print("restore",repr(event.restore_results),file=sys.stderr); results["rollbacks"].append')
    result=original(self,body,*args,**kwargs)
    if "rollbacks" in result and result["rollbacks"]!=[[True,1,0],[True,1,0]]: print(result,flush=True)
    return result
c.Sandbox.run=scenario
real=c.subprocess.run
def report(*args,**kwargs):
    p=real(*args,**kwargs)
    if p.stderr: print(p.stderr,flush=True)
    return p
c.subprocess.run=report
for i in range(int(sys.argv[1])):
    it=c.sandbox.__wrapped__()
    s=next(it)
    try:
        if not i%20: print(os.getpid(), i, s.root,flush=True)
        if sys.argv[2]=="rollback":
            t.test_approved_external_file_rolls_back_each_turn(s,'write_file',False)
        else:
            w.test_git_commits_in_a_linked_worktree(s,w.home.__wrapped__(s),False,"WT")
    except Exception as exc:print("FAILED",i,s.root,exc,flush=True)
    finally:it.close()

print("done", i+1)
