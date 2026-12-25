import urllib.request, urllib.parse, re, sys, json
B="https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
def lista(prefix, delim="/"):
    out=[];marker=""
    while True:
        q={"prefix":prefix,"max-keys":"1000"}
        if delim: q["delimiter"]=delim
        if marker: q["marker"]=marker
        x=urllib.request.urlopen(B+"?"+urllib.parse.urlencode(q),timeout=60).read().decode()
        pre=re.findall(r"<CommonPrefixes><Prefix>(.*?)</Prefix>",x)
        keys=re.findall(r"<Key>(.*?)</Key>.*?<Size>(\d+)</Size>",x)
        out+=pre if delim else [(k,int(s)) for k,s in keys]
        if delim and keys: out+= [k for k,_ in keys]
        if "<IsTruncated>true" not in x: break
        m=re.search(r"<NextMarker>(.*?)</NextMarker>",x)
        marker=m.group(1) if m else (keys[-1][0] if keys else pre[-1])
    return out
if __name__=="__main__":
    for p in sys.argv[1:]:
        for o in lista(p): print(o)
