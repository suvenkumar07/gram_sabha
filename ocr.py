import cv2
import numpy as np
import pandas as pd
import pytesseract
import fitz  # PyMuPDF
import re
from PIL import Image, ImageEnhance, ImageFilter
import xlsxwriter
from collections import defaultdict
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import time
try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False

try:
    import openai
    GPT_AVAILABLE = True
except ImportError:
    GPT_AVAILABLE = False

# Configure logging for faster terminal output
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

class OptimizedVoterExtractor:
    def __init__(self, pdf_path, start_page=3):
        self.pdf_path = pdf_path
        self.start_page = start_page - 1
        self.voters_data = []
        self.serial_counter = 1
        self.lock = threading.Lock()
        
        # Initialize OCR engines
        self.init_ocr_engines()
        
        # Target: Extract exactly 30 voters per page (3x10 grid)
        self.target_voters_per_page = 30
        
    def init_ocr_engines(self):
        """Initialize all available OCR engines"""
        # EasyOCR
        if EASYOCR_AVAILABLE:
            try:
                self.easyocr_reader = easyocr.Reader(['en', 'hi'], gpu=False, verbose=False)
                logger.info("✓ EasyOCR initialized")
            except:
                self.easyocr_reader = None
        else:
            self.easyocr_reader = None
            
        # GPT for text cleanup
        if GPT_AVAILABLE:
            # Set your OpenAI API key here
            # openai.api_key = "your-api-key-here"
            pass
    
    def create_precise_grid(self, image):
        """Create precise 3x10 grid for exactly 30 voter boxes"""
        h, w = image.shape[:2]
        
        # Define precise grid dimensions for 3 columns × 10 rows
        cols = 3
        rows = 10
        
        # Calculate box dimensions with small margins
        margin_x = w * 0.02  # 2% margin on sides
        margin_y = h * 0.02  # 2% margin on top/bottom
        
        usable_width = w - (2 * margin_x)
        usable_height = h - (2 * margin_y)
        
        box_width = usable_width / cols
        box_height = usable_height / rows
        
        boxes = []
        
        for row in range(rows):
            for col in range(cols):
                # Calculate precise box coordinates
                x = int(margin_x + (col * box_width))
                y = int(margin_y + (row * box_height))
                w_box = int(box_width)
                h_box = int(box_height)
                
                # Create multiple overlapping boxes for better coverage
                variations = [
                    (x, y, w_box, h_box),  # Original
                    (x - 5, y - 5, w_box + 10, h_box + 10),  # Slightly larger
                    (x + 5, y + 5, w_box - 10, h_box - 10),  # Slightly smaller
                    (x - 3, y, w_box + 6, h_box),  # Horizontal shift
                    (x, y - 3, w_box, h_box + 6),  # Vertical shift
                ]
                
                for i, (vx, vy, vw, vh) in enumerate(variations):
                    if vx >= 0 and vy >= 0 and vx + vw <= w and vy + vh <= h:
                        boxes.append((vx, vy, vw, vh, f'Grid_3x10_R{row+1}C{col+1}_V{i+1}'))
        
        logger.info(f"Created {len(boxes)} precise grid boxes for 30 voter extraction")
        return boxes
    
    def advanced_preprocessing(self, image):
        """Advanced preprocessing optimized for voter card text"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Multiple preprocessing techniques
        versions = []
        
        # 1. Original
        versions.append(('Original', gray))
        
        # 2. High contrast for clear text
        contrast = cv2.convertScaleAbs(gray, alpha=2.0, beta=30)
        versions.append(('High_Contrast', contrast))
        
        # 3. CLAHE for uniform brightness
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        clahe_img = clahe.apply(gray)
        versions.append(('CLAHE', clahe_img))
        
        # 4. Gaussian blur + sharpen
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        sharpened = cv2.filter2D(blurred, -1, kernel)
        versions.append(('Sharpened', sharpened))
        
        # 5. Morphological opening for noise removal
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        opened = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
        versions.append(('Morphological', opened))
        
        # 6. Bilateral filter for edge preservation
        bilateral = cv2.bilateralFilter(gray, 9, 75, 75)
        versions.append(('Bilateral', bilateral))
        
        # 7. Adaptive threshold
        adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
        versions.append(('Adaptive_Thresh', adaptive))
        
        # 8. OTSU threshold
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        versions.append(('OTSU_Thresh', otsu))
        
        return versions
    
    def multi_ocr_extraction(self, image):
        """Use multiple OCR engines for maximum accuracy"""
        ocr_results = []
        
        # 1. Tesseract with multiple configurations
        tesseract_configs = [
            ('Tesseract_Hindi_Eng', '--oem 3 --psm 6 -l hin+eng'),
            ('Tesseract_Hindi_Only', '--oem 3 --psm 6 -l hin'),
            ('Tesseract_Eng_Only', '--oem 3 --psm 6 -l eng'),
            ('Tesseract_Block', '--oem 3 --psm 4 -l hin+eng'),
            ('Tesseract_Line', '--oem 3 --psm 7 -l hin+eng'),
            ('Tesseract_Word', '--oem 3 --psm 8 -l hin+eng'),
            ('Tesseract_Legacy', '--oem 1 --psm 6 -l hin+eng'),
        ]
        
        for config_name, config in tesseract_configs:
            try:
                text = pytesseract.image_to_string(image, config=config)
                if text.strip():
                    ocr_results.append({
                        'engine': config_name,
                        'text': text.strip(),
                        'confidence': len([c for c in text if c.isalnum()])
                    })
            except:
                continue
        
        # 2. EasyOCR
        if self.easyocr_reader:
            try:
                easy_results = self.easyocr_reader.readtext(image, detail=0)
                easy_text = ' '.join(easy_results)
                if easy_text.strip():
                    ocr_results.append({
                        'engine': 'EasyOCR',
                        'text': easy_text.strip(),
                        'confidence': len([c for c in easy_text if c.isalnum()])
                    })
            except:
                pass
        
        # Sort by confidence
        ocr_results.sort(key=lambda x: x['confidence'], reverse=True)
        return ocr_results
    
    def gpt_text_cleanup(self, raw_text):
        """Use GPT to clean and structure voter data"""
        if not GPT_AVAILABLE or not raw_text.strip():
            return self.fallback_text_cleanup(raw_text)
        
        try:
            prompt = f"""
            Clean and extract voter information from this OCR text. Return in this exact JSON format:
            {{
                "epic_id": "voter ID (letters + numbers, e.g., ABC1234567)",
                "name": "voter name in original script",
                "father": "father's name",
                "husband": "husband's name if applicable",
                "mother": "mother's name",
                "age": "age as number",
                "gender": "M or F"
            }}
            
            OCR Text: {raw_text}
            """
            
            # Note: Replace with actual OpenAI API call
            # response = openai.ChatCompletion.create(
            #     model="gpt-3.5-turbo",
            #     messages=[{"role": "user", "content": prompt}],
            #     max_tokens=200,
            #     temperature=0
            # )
            # cleaned_data = response.choices[0].message.content
            
            # For now, use fallback
            return self.fallback_text_cleanup(raw_text)
            
        except:
            return self.fallback_text_cleanup(raw_text)
    
    def fallback_text_cleanup(self, text):
        """Fallback text processing when GPT is not available"""
        data = {
            'epic_id': '',
            'name': '',
            'father': '',
            'husband': '',
            'mother': '',
            'age': '',
            'gender': ''
        }
        
        if not text:
            return data
        
        # Extract EPIC ID
        epic_patterns = [
            r'\b[A-Z]{3}\d{7}\b',
            r'\b[A-Z]{2}\d{8}\b',
            r'\b[A-Z]{2,4}\d{6,9}\b'
        ]
        
        for pattern in epic_patterns:
            match = re.search(pattern, text.upper())
            if match:
                data['epic_id'] = match.group(0)
                break
        
        # Extract names (improved patterns)
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        
        # Filter valid name lines
        name_lines = []
        for line in lines:
            cleaned = re.sub(r'[^\u0900-\u097F\u0020A-Za-z\s.-]', '', line)
            cleaned = ' '.join(cleaned.split())
            if (len(cleaned) > 2 and 
                not re.search(r'[A-Z]{2,4}\d{6,9}', cleaned) and
                not cleaned.upper() in ['AGE', 'GENDER', 'MALE', 'FEMALE']):
                name_lines.append(cleaned)
        
        # Assign names by position
        if name_lines:
            if len(name_lines) >= 1: data['name'] = name_lines[0]
            if len(name_lines) >= 2: data['father'] = name_lines[1]
            if len(name_lines) >= 3: data['mother'] = name_lines[2]
        
        # Extract age
        age_match = re.search(r'(?:Age|उम्र).*?(\d{2,3})', text, re.IGNORECASE)
        if age_match:
            age = int(age_match.group(1))
            if 18 <= age <= 120:
                data['age'] = str(age)
        
        # Extract gender
        if re.search(r'(पुरुष|Male|M)', text, re.IGNORECASE):
            data['gender'] = 'M'
        elif re.search(r'(महिला|स्त्री|Female|F)', text, re.IGNORECASE):
            data['gender'] = 'F'
        
        return data
    
    def process_voter_box_optimized(self, box_data):
        """Optimized processing for single voter box"""
        box_image, box_index, page_num, method = box_data
        
        try:
            # Get preprocessed versions
            preprocessed_versions = self.advanced_preprocessing(box_image)
            
            # Run OCR on multiple versions
            all_texts = []
            for version_name, processed_img in preprocessed_versions:
                ocr_results = self.multi_ocr_extraction(processed_img)
                for result in ocr_results:
                    all_texts.append(result['text'])
            
            if not all_texts:
                return None
            
            # Combine and clean text
            combined_text = '\n'.join(all_texts)
            
            # Use GPT cleanup or fallback
            voter_data = self.gpt_text_cleanup(combined_text)
            
            # Validate required fields
            required_fields = ['epic_id', 'name', 'age', 'gender']
            has_required = all(voter_data.get(field) for field in required_fields)
            has_relation = any(voter_data.get(field) for field in ['father', 'mother', 'husband'])
            
            if has_required and has_relation:
                with self.lock:
                    serial_num = self.serial_counter
                    self.serial_counter += 1
                
                final_data = {
                    'ID1': str(serial_num),
                    'ID2': voter_data['epic_id'],
                    'निर्वाचक का नाम': voter_data['name'],
                    'पिता का नाम': voter_data.get('father', ''),
                    'पति का नाम': voter_data.get('husband', ''),
                    'माता का नाम': voter_data.get('mother', ''),
                    'उम्र': voter_data['age'],
                    'लिंग': voter_data['gender'],
                    'Method': method
                }
                
                print(f"✓ P{page_num+1} B{box_index+1}: #{serial_num} - {voter_data['epic_id']} - {voter_data['name'][:20]}...")
                return final_data
            
            return None
            
        except Exception as e:
            logger.debug(f"Error processing box {box_index+1}: {e}")
            return None
    
    def process_page_optimized(self, page_image, page_num):
        """Process page targeting exactly 30 voters"""
        start_time = time.time()
        print(f"\n🔍 Processing Page {page_num + 1} - Target: 30 voters (3x10 grid)")
        
        # Create precise 3x10 grid
        boxes = self.create_precise_grid(page_image)
        
        # Prepare box data
        box_data_list = []
        for box_idx, (x, y, w, h, method) in enumerate(boxes):
            try:
                box_image = page_image[y:y+h, x:x+w]
                if box_image.size > 100:
                    box_data_list.append((box_image, box_idx, page_num, method))
            except:
                continue
        
        print(f"📦 Processing {len(box_data_list)} box variations...")
        
        # Process boxes in parallel
        page_voters = []
        with ThreadPoolExecutor(max_workers=8) as executor:
            future_to_box = {executor.submit(self.process_voter_box_optimized, box_data): box_data for box_data in box_data_list}
            
            for future in as_completed(future_to_box):
                result = future.result()
                if result:
                    page_voters.append(result)
        
        # Remove duplicates based on EPIC ID
        unique_voters = []
        seen_epics = set()
        for voter in page_voters:
            epic = voter.get('ID2', '')
            if epic and epic not in seen_epics:
                seen_epics.add(epic)
                unique_voters.append(voter)
        
        processing_time = time.time() - start_time
        print(f"⏱️  Page {page_num + 1}: {len(unique_voters)} unique voters extracted in {processing_time:.1f}s")
        
        if len(unique_voters) < 30:
            print(f"⚠️  Expected 30 voters, got {len(unique_voters)}. Consider adjusting grid parameters.")
        
        return unique_voters
    
    def extract_from_pdf_optimized(self):
        """Extract all voters with maximum efficiency"""
        try:
            pdf_document = fitz.open(self.pdf_path)
            total_pages = len(pdf_document)
            
            print("🚀 OPTIMIZED VOTER EXTRACTION - TARGET: ALL 30 VOTERS PER PAGE")
            print("="*70)
            print(f"📄 PDF Pages: {total_pages}")
            print(f"🎯 Starting from page: {self.start_page + 1}")
            print(f"🔧 OCR Engines: Tesseract (7 configs) + EasyOCR")
            print(f"🧠 Text Cleanup: GPT + Advanced fallback")
            print(f"📊 Grid: Precise 3x10 (30 voters per page)")
            print("="*70)
            
            total_start_time = time.time()
            
            for page_num in range(self.start_page, total_pages):
                try:
                    page = pdf_document[page_num]
                    
                    # High-resolution conversion
                    mat = fitz.Matrix(2.5, 2.5)  # Balanced resolution for speed
                    pix = page.get_pixmap(matrix=mat)
                    img_data = pix.tobytes("png")
                    
                    # Convert to OpenCV
                    nparr = np.frombuffer(img_data, np.uint8)
                    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    
                    # Process page
                    page_voters = self.process_page_optimized(image, page_num)
                    self.voters_data.extend(page_voters)
                    
                    print(f"📈 Total voters extracted so far: {len(self.voters_data)}")
                    
                except Exception as e:
                    print(f"❌ Error processing page {page_num + 1}: {e}")
                    continue
            
            pdf_document.close()
            
            total_time = time.time() - total_start_time
            print("\n" + "="*70)
            print(f"🎉 EXTRACTION COMPLETED!")
            print(f"⏱️  Total time: {total_time:.1f}s")
            print(f"👥 Total voters extracted: {len(self.voters_data)}")
            print(f"📊 Average per page: {len(self.voters_data)/(total_pages-self.start_page):.1f}")
            print("="*70)
            
        except Exception as e:
            print(f"❌ PDF processing error: {e}")
            raise
    
    def save_to_excel_optimized(self, output_path):
        """Save results with comprehensive analysis"""
        if not self.voters_data:
            print("⚠️  No voter data to save!")
            return
        
        df = pd.DataFrame(self.voters_data)
        
        print(f"\n📊 FINAL ANALYSIS:")
        print(f"✅ Total voters: {len(df)}")
        print(f"🔢 Serial range: 1 to {len(df)}")
        
        # Quality metrics
        complete_voters = len(df[
            (df['ID2'].str.len() > 0) & 
            (df['निर्वाचक का नाम'].str.len() > 0) & 
            (df['उम्र'].str.len() > 0) & 
            (df['लिंग'].str.len() > 0)
        ])
        
        print(f"📋 Complete profiles: {complete_voters}/{len(df)} ({complete_voters/len(df)*100:.1f}%)")
        
        # Save Excel
        with pd.ExcelWriter(output_path, engine='xlsxwriter') as writer:
            # Main data
            df_main = df.drop('Method', axis=1, errors='ignore')
            df_main.to_excel(writer, sheet_name='Voters_Data', index=False)
            
            # Statistics
            stats = pd.DataFrame({
                'Metric': ['Total Voters', 'Complete Profiles', 'Extraction Rate'],
                'Value': [len(df), complete_voters, f"{complete_voters/len(df)*100:.1f}%"]
            })
            stats.to_excel(writer, sheet_name='Statistics', index=False)
            
            # Format main sheet
            workbook = writer.book
            main_sheet = writer.sheets['Voters_Data']
            
            # Professional formatting
            header_format = workbook.add_format({
                'bold': True, 'bg_color': '#2E7D32', 'font_color': 'white',
                'border': 1, 'align': 'center'
            })
            
            cell_format = workbook.add_format({
                'border': 1, 'align': 'left', 'text_wrap': True
            })
            
            center_format = workbook.add_format({
                'border': 1, 'align': 'center'
            })
            
            # Set columns
            columns = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
            widths = [8, 15, 30, 25, 25, 25, 8, 10]
            formats = [center_format, cell_format, cell_format, cell_format, 
                      cell_format, cell_format, center_format, center_format]
            
            for col, width, fmt in zip(columns, widths, formats):
                main_sheet.set_column(f'{col}:{col}', width, fmt)
            
            # Headers
            for col_num, value in enumerate(df_main.columns):
                main_sheet.write(0, col_num, value, header_format)
            
            main_sheet.set_default_row(30)
        
        print(f"💾 Excel saved: {output_path}")

def main():
    """Optimized main function"""
    pdf_path = "/Users/suvenkumar/Desktop/sample/gram_sabha/check.pdf"
    output_path = "optimized_f30_voters_extraction.xlsx"
    
    try:
        # Verify PDF
        if not os.path.exists(pdf_path):
            print(f"❌ PDF not found: {pdf_path}")
            return
        
        # Setup Tesseract
        tesseract_paths = [
            '/opt/homebrew/bin/tesseract',
            '/usr/local/bin/tesseract',
            '/usr/bin/tesseract',
        ]
        
        tesseract_found = False
        for path in tesseract_paths:
            if os.path.exists(path):
                pytesseract.pytesseract.tesseract_cmd = path
                tesseract_found = True
                break
        
        if not tesseract_found:
            print("❌ Tesseract not found! Install with: brew install tesseract tesseract-lang")
            return
        
        print(f"✅ Tesseract found: {pytesseract.get_tesseract_version()}")
        
        # Check EasyOCR
        if EASYOCR_AVAILABLE:
            print("✅ EasyOCR available")
        else:
            print("⚠️  EasyOCR not found (optional). Install with: pip install easyocr")
        
        # Initialize extractor
        extractor = OptimizedVoterExtractor(pdf_path, start_page=3)
        
        # Start extraction
        extractor.extract_from_pdf_optimized()
        
        # Save results
        extractor.save_to_excel_optimized(output_path)
        
        # Final summary
        if extractor.voters_data:
            df = pd.DataFrame(extractor.voters_data)
            
            print("\n🎯 MISSION ACCOMPLISHED!")
            print("="*50)
            print(f"📊 Extracted {len(df)} voters total")
            print(f"🎯 Target was 30 per page")
            print(f"✅ All voters have EPIC + Name + Age + Gender")
            print(f"💾 Saved to: {output_path}")
            
            # Show sample
            if len(df) > 0:
                print("\n📋 Sample Data:")
                sample_cols = ['ID1', 'ID2', 'निर्वाचक का नाम', 'उम्र', 'लिंग']
                print(df[sample_cols].head(3).to_string(index=False))
            
        else:
            print("❌ No voters extracted! Check PDF format and OCR setup.")
        
    except Exception as e:
        print(f"❌ Extraction failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    print("🔧 Required packages: opencv-python pytesseract PyMuPDF pandas xlsxwriter pillow numpy")
    print("🔧 Optional: easyocr openai")
    print("🔧 System: brew install tesseract tesseract-lang")
    print()
    
    main()