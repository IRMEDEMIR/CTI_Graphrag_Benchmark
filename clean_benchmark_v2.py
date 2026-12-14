import json, re, hashlib, html
from pathlib import Path
from collections import Counter

def digest(t):
    return hashlib.sha256(t.encode('utf-8')).hexdigest()

CUT = {'CTI-243':'Join our research team at the Microsoft Security Summit', 'CTI-246':'From Edge Appliances to Fileless Windows Residency:', 'CTI-247':'From Edge Appliances to Fileless Windows Residency:', 'CTI-248':'For additional information on UNC2452, register for our webinar', 'CTI-249':'This product is provided subject to this Notification', 'CTI-250':'For the latest security research from the Microsoft Threat Intelligence community'}
DROP = ('Access to this page requires authorization.', 'Need help with this topic?', 'Want to try using Ask Learn', 'Download the PDF version', 'Download the original PDF version', 'For a downloadable', 'Listen to Microsoft experts discuss', 'Visit this page for more blogs', 'For more security research from', 'To get notified about new publications', 'Table 1: Domains used by Kimsuky', 'Table 2: Redacted domains used by Kimsuky')

def clean(r):
    t=r['text']; marker=CUT.get(r['id'])
    if marker and marker in t: t=t.split(marker,1)[0]
    if r['source']=='MITRE ATT&CK':
        t=re.sub(r'\[([^\]]+)\]\(https?://[^)]+\)',r'\1',t)
        t=re.sub(r'\(Citation:[^)]*\)','',t)
        t=re.sub(r'</?code>','',t)
    seen=set(); out=[]
    for p in re.split(r'\n\s*\n',t):
        p=re.sub(r'\s+',' ',html.unescape(p)).strip()
        if not p or p.startswith(DROP): continue
        if re.match(r'^AA\d{2}-\d+[A-Z].*\((?:XML|JSON|PDF),',p): continue
        key=p.casefold()
        if key in seen: continue
        seen.add(key); out.append(p)
    return '\n\n'.join(out)

def main():
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument('--data-dir',type=Path,default=Path(__file__).resolve().parent/'data'/'benchmark_v2'); args=parser.parse_args()
    d=args.data_dir; raw=json.loads((d/'cti_reports_raw.json').read_text(encoding='utf-8')); assert len(raw)==50 and len({r['id'] for r in raw})==50
    result=[]; audit=[]
    for r in raw:
        assert digest(r['text'])==r['content_sha256'],r['id']
        t=clean(r); assert t,r['id']
        n=len(t.split()); result.append(dict(r,text=t,content_sha256=digest(t),raw_content_sha256=r['content_sha256']))
        audit.append(dict(id=r['id'],raw_words=len(r['text'].split()),clean_words=n,needs_summary=n>300,review_status='pending'))
    for name,obj in [('cti_reports_cleaned.json',result),('cleaning_audit.json',audit)]:
        (d/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Reports:',len(result),'Raw words:',sum(x['raw_words'] for x in audit),'Clean words:',sum(x['clean_words'] for x in audit),'Needs summary:',sum(x['needs_summary'] for x in audit))
if __name__=='__main__': main()
