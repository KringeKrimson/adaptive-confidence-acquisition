"""Typeset the course paper with official ACL style; no research evaluation runs."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from pypdf import PdfReader

REPOSITORY_URL = "https://github.com/KringeKrimson/adaptive-confidence-acquisition"
VIDEO_PENDING = "[PENDING:"

REPO=Path(__file__).resolve().parents[1]


def build(out, pdf=None, require_video=False):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    source=REPO/'deliverables'
    pdflatex=shutil.which('pdflatex');bibtex=shutil.which('bibtex')
    if not pdflatex or not bibtex:
        raise RuntimeError('Install TeX Live/MacTeX with pdflatex and bibtex, or upload the included LaTeX source to Overleaf')
    subprocess.run([sys.executable,str(REPO/'scripts/reproduce_paper.py'),'--out',str(out/'assets')],check=True)
    env=dict(os.environ,BIBINPUTS=str(source)+os.pathsep,BSTINPUTS=str(source)+os.pathsep)
    def run(command, name, cwd):
        result=subprocess.run(command,cwd=cwd,env=env,capture_output=True,text=True)
        (out/name).write_text(result.stdout+result.stderr)
        if result.returncode:
            raise RuntimeError(f'Typesetting failed; inspect {out/name}')
    arg=r'\def\paperfigures{'+(out/'assets/figures').as_posix()+r'/}\input{REPORT.tex}'
    command=[pdflatex,'-interaction=nonstopmode','-halt-on-error','-jobname=COMP4901B_report',
             f'-output-directory={out}',arg]
    run(command,'latex-pass-1.txt',source)
    run([bibtex,'COMP4901B_report'],'bibtex.txt',out)
    for i in [2,3]:run(command,f'latex-pass-{i}.txt',source)
    log=(out/'COMP4901B_report.log').read_text()
    if 'undefined references' in log or 'There were undefined citations' in log:
        raise RuntimeError('Resolve undefined references/citations before delivery')
    if re.search(r'Overfull \\[hv]box',log):
        raise RuntimeError('Resolve overfull boxes before delivery; see the TeX log')
    result=out/'COMP4901B_report.pdf';reader=PdfReader(result)
    text=[p.extract_text() or '' for p in reader.pages]
    references=next((i for i,t in enumerate(text) if 'References' in [line.strip() for line in t.splitlines()]), -1)
    if references != 6:
        raise RuntimeError(f'References start on page {references+1}; the course requires exactly six main pages')
    if 'Acknowledgments and Author' not in ' '.join(text[references:]):
        raise RuntimeError('Acknowledgments and author contributions must appear after the main text')
    if re.search(r'\\appendix\b', (source/'REPORT.tex').read_text()):
        raise RuntimeError('Keep supplementary appendices in the repository')
    uris = []
    for annotation in reader.pages[0].get('/Annots', []):
        target = annotation.get_object().get('/A', {}).get('/URI')
        if target:
            uris.append(str(target))
    if REPOSITORY_URL not in uris:
        raise RuntimeError('First page is missing the embedded GitHub URL')
    video_pending = VIDEO_PENDING in text[0]
    video_urls = [uri for uri in uris if uri.startswith(('https://','http://'))
                  and not uri.startswith(REPOSITORY_URL)]
    if not video_pending and len(set(video_urls)) != 1:
        raise RuntimeError('Embed one presentation video URL on the first page')
    if video_pending and require_video:
        raise RuntimeError('The PDF still has the presentation video placeholder')
    receipt=dict(total_pages=len(text),main_pages=references,references_start_page=references+1,
                 github_url=REPOSITORY_URL,video_url=video_urls[0] if not video_pending else None,
                 saved_results_only=True,new_research_inference=False)
    (out/'validation.json').write_text(json.dumps(receipt,indent=2)+'\n')
    if pdf:
        destination=Path(pdf).resolve();destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(result,destination);result=destination
    print(f'Validated {references} main pages, {len(text)} total pages: {result}')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',default='outputs/paper-build')
    parser.add_argument('--pdf',help='Optional final PDF destination')
    parser.add_argument('--require-video', action='store_true', help='Reject the draft video placeholder')
    args=parser.parse_args();build(args.out,args.pdf,args.require_video)
