"""Collect candidate Creative Commons food photos from Wikimedia Commons.
Requires internet. Review labels and licenses before training.
"""
import csv
import re
import time
from pathlib import Path
import requests
from PIL import Image
from io import BytesIO

import json
RECIPES = json.loads(Path('recipes.json').read_text())
SEARCHES = {key: [recipe['name'] + ' food dish'] for key, recipe in RECIPES.items()}

ROOT = Path('dataset_candidates')
ROOT.mkdir(exist_ok=True)
API = 'https://commons.wikimedia.org/w/api.php'
HEADERS = {'User-Agent': 'OmaniCuisineStudentResearch/0.1 (educational image classification)'}
with open('candidate_attributions.csv','w',newline='',encoding='utf8') as f:
 writer=csv.writer(f)
 writer.writerow(['proposed_label','file','commons_page','license','artist','description','status'])
 for label, searches in SEARCHES.items():
  folder=ROOT/label
  folder.mkdir(exist_ok=True)
  seen=set()
  for query in searches:
   try:
    data=requests.get(API,params={'action':'query','generator':'search','gsrsearch':query+' filetype:bitmap','gsrnamespace':6,'gsrlimit':30,'prop':'imageinfo','iiprop':'url|extmetadata','iiurlwidth':640,'format':'json'},headers=HEADERS,timeout=25).json()
    pages=data.get('query',{}).get('pages',{}).values()
    for page in pages:
     info=(page.get('imageinfo') or [{}])[0]
     title=page.get('title','')
     if title in seen: continue
     seen.add(title)
     meta=info.get('extmetadata',{})
     license_name=re.sub('<[^>]*>','',meta.get('LicenseShortName',{}).get('value',''))
     artist=re.sub('<[^>]*>','',meta.get('Artist',{}).get('value',''))[:300]
     description=re.sub('<[^>]*>','',meta.get('ImageDescription',{}).get('value',''))[:300]
     url=info.get('thumburl') or info.get('url')
     filename=re.sub(r'[^a-zA-Z0-9_-]','_',title)[:90]+'.jpg'
     status='skipped'
     if url and ('CC' in license_name or 'Public domain' in license_name):
      try:
       response=requests.get(url,headers=HEADERS,timeout=25)
       response.raise_for_status()
       img=Image.open(BytesIO(response.content)).convert('RGB')
       img.save(folder/filename,quality=88)
       status='downloaded; NEEDS MANUAL LABEL REVIEW'
      except Exception as e: status='download error: '+str(e)[:100]
     writer.writerow([label,filename,'https://commons.wikimedia.org/wiki/'+title.replace(' ','_'),license_name,artist,description,status])
     time.sleep(.2)
   except Exception as e: print('Search failed:',query,e)
print('Review all candidate images manually. Move only correctly labeled dish images into dataset/<class>/, then train.')
