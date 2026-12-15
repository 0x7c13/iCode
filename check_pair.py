import socket, sys, os, subprocess, collections, time, select
def send(s, fd):
    socket.send_fds(s,[b"1"],[fd])
def receive(s):
    data,fds,_,_=socket.recv_fds(s,1,1)
    assert data==b"1" and len(fds)==1
    return socket.socket(fileno=fds[0])
def check(s):
    if not select.select([s],[],[],1)[0]:return "timeout"
    try:
        data,fds,flags,_=socket.recv_fds(s,4,16)
        if data==b"test":return "ok"
        return "bad "+str((data,flags))
    except OSError as e: return str(e)
N=6000
modes=["immediate","ack","reverse"]
if len(sys.argv)>1:
    c=socket.socket(fileno=int(sys.argv[1]))
    for mode in modes:
        for i in range(N):
            if mode=="reverse":
                b=receive(c)
            else:
                a,b=socket.socketpair()
                send(c,a.fileno())
                if mode=="immediate":a.close()
            if mode!="reverse":
                assert c.recv(1)==b"k"
                if mode=="ack":a.close()
            c.sendall(b"k")
            with b:
                try: b.sendall(b"test")
                except OSError: pass
    sys.exit()
c,other=socket.socketpair()
p=subprocess.Popen([sys.executable,__file__,str(other.fileno())],pass_fds=[other.fileno()],stdin=subprocess.DEVNULL)
other.close()
for mode in modes:
    errors=collections.Counter()
    for i in range(N):
        if mode=="reverse":
            a,b=socket.socketpair()
            send(c,b.fileno())
        else:
            a=receive(c)
            c.sendall(b"k")
        assert c.recv(1)==b"k"
        if mode=="reverse":b.close()
        with a:
            errors[check(a)]+=1
    print(mode, errors,flush=True)
assert p.wait()==0
