import cv2
import easyocr
import re
import math
import numpy as np

class DateExtractor:
    def __init__(self):
       
        print("Loading EasyOCR Model... ")
        
        self.reader = easyocr.Reader(['en'], gpu=False) 

        
        self.date_pattern = re.compile(r'(?:\d{1,2}[./-]\d{1,2}[./-]\d{2,4})|(?:\d{1,2}[./-]\d{4})|(?:[A-Z]{3}[./-]\d{2,4})|(?:[A-Z]{3}\s\d{2,4})')

        self.keywords = {
            'Expiry': ['EXP', 'EXPIRY', 'BEST BEFORE', 'BB', 'E.', 'USE BY', 'VALIDITY', 'VAL', 'EXP DATE'],
            'Mfg': ['MFG', 'MFD', 'PROD', 'MANUFACTURED', 'P.', 'PKD', 'DATE OF MFG', 'MFG DATE'],
            'Batch': ['BATCH', 'LOT No', 'LOT', 'L.', 'B.NO', 'BATCH NO']
        }

    def _clean_text(self, txt):
        
        return txt.upper().replace(':', '').replace(',', '.').replace('O', '0').replace('I', '1').replace('S', '5')

    def extract(self, img_bytes):
       
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            return {'error': 'Could not decode image'}

        
        h, w, _ = img.shape
        scale = 1
        if h < 1000:
            scale = 2
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        
     
        results = self.reader.readtext(img, detail=1)

        found_entries = [] 
        final_result = {'Expiry': None, 'Mfg': None, 'Batch': None}

        
        for (bbox, text, prob) in results:
            clean = self._clean_text(text)
            entry = {'text': text, 'clean': clean, 'box': bbox, 'type': 'unknown', 'val': None}
            
          
            for k_type, k_list in self.keywords.items():
                if any(k in clean for k in k_list):
                    entry['type'] = 'key_' + k_type
                    break
            
           
            date_match = self.date_pattern.search(clean)
            if date_match:
                entry['val'] = date_match.group(0)
                if entry['type'] == 'unknown':
                    entry['type'] = 'date_candidate'
            
            found_entries.append(entry)


        used_dates = []
        
        
        for item in found_entries:
            if item['type'].startswith('key_'):
                key_type = item['type'].replace('key_', '')
                
               
                if item['val']:
                    final_result[key_type] = item['val']
                    continue

               
                best_dist = float('inf')
                best_candidate = None
                
                
                key_cy = (item['box'][0][1] + item['box'][2][1]) / 2
                key_h = item['box'][2][1] - item['box'][1][1]
                key_right = item['box'][1][0]
                
                for cand in found_entries:
                    if cand['type'] == 'date_candidate' and cand['val'] not in used_dates:
                        
                        cand_cy = (cand['box'][0][1] + cand['box'][2][1]) / 2
                        cand_left = cand['box'][0][0]
                        
                        
                        vert_diff = abs(key_cy - cand_cy)
                        
                        
                        horiz_dist = cand_left - key_right

                        
                        same_line = (vert_diff < key_h * 2.0) and (horiz_dist < key_h * 15) and (horiz_dist > -key_h)
                        
                        if same_line:
                            dist = math.sqrt(vert_diff**2 + horiz_dist**2)
                            if dist < best_dist:
                                best_dist = dist
                                best_candidate = cand

                if best_candidate:
                    final_result[key_type] = best_candidate['val']
                    used_dates.append(best_candidate['val'])

        
        if final_result['Expiry'] is None and final_result['Mfg'] is None:
            orphans = [e['val'] for e in found_entries if e['type'] == 'date_candidate' and e['val'] not in used_dates]
            if len(orphans) == 1:
                final_result['Mfg'] = orphans[0]
                print(f"Fallback: Assuming {orphans[0]} is MFG date.")

        return final_result