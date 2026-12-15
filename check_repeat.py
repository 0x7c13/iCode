from tests.foundation.sandbox import conftest as c, test_write_control as t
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
        t.test_a_tools_mkdir_and_rename_land_where_the_kernel_says(s,t.home.__wrapped__(s))
    except Exception as exc:print("FAILED",i,s.root,exc,flush=True)
    finally:it.close()

print("done", i+1)
