#!/usr/bin/env python3
"""
Smart Slide Extractor - Extracts ONLY slides, filtering out face-focused frames
Uses scene change detection, face detection exclusion, and perceptual hashing
"""

import cv2
import numpy as np
import os
import sys
from pathlib import Path
from tqdm import tqdm
from PIL import Image
import imagehash
import img2pdf

# ========== CONFIGURATION ==========
# Scene change detection
SCENE_CHANGE_THRESHOLD = 35.0  # MSE threshold for detecting slide change
SAMPLE_INTERVAL = 30  # Check every Nth frame (30 = 1 per second at 30fps)

# Face detection - EXCLUDE frames with faces
FACE_AREA_THRESHOLD = 0.03  # If face occupies more than 3% of frame, skip it
MIN_FACE_SIZE = 50  # Minimum face size in pixels

# Slide detection - RELAXED to avoid missing slides
MIN_EDGE_DENSITY = 0.005  # Very low - almost any content passes
MIN_BRIGHTNESS_VARIANCE = 100  # Very low threshold

# Duplicate detection
HASH_SIZE = 8
HASH_THRESHOLD = 5  # Stricter duplicate detection to catch more unique slides

# Output
OUTPUT_DIR = "extracted_slides_v2"
# ===================================


class SmartSlideExtractor:
    def __init__(self, video_path):
        self.video_path = video_path
        self.video_name = Path(video_path).stem
        self.output_dir = Path(video_path).parent / OUTPUT_DIR
        self.output_dir.mkdir(exist_ok=True)
        
        # Load face detector (Haar Cascade)
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
        # Track unique slides
        self.seen_hashes = []
        self.slide_count = 0
        self.saved_slides = []
    
    def has_significant_faces(self, frame):
        """Check if frame has significant face coverage (should be excluded)"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame_area = frame.shape[0] * frame.shape[1]
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(MIN_FACE_SIZE, MIN_FACE_SIZE)
        )
        
        if len(faces) == 0:
            return False
        
        # Calculate total face area
        total_face_area = sum(w * h for (x, y, w, h) in faces)
        face_ratio = total_face_area / frame_area
        
        # If faces occupy significant portion, skip this frame
        return face_ratio > FACE_AREA_THRESHOLD
    
    def is_slide_like(self, frame):
        """Check if frame looks like a presentation slide - RELAXED version"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Only reject completely black or white frames
        mean_brightness = np.mean(gray)
        if mean_brightness < 10 or mean_brightness > 250:
            return False
        
        # Only reject completely uniform frames (no content at all)
        variance = np.var(gray)
        if variance < MIN_BRIGHTNESS_VARIANCE:
            return False
        
        # Accept almost everything else - let face detection do the filtering
        return True
    
    def is_unique_slide(self, frame):
        """Check if this slide is unique using perceptual hashing"""
        # Convert to PIL Image
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        
        # Calculate hash
        img_hash = imagehash.average_hash(pil_img, hash_size=HASH_SIZE)
        
        # Check against seen hashes
        for seen_hash in self.seen_hashes:
            if abs(img_hash - seen_hash) <= HASH_THRESHOLD:
                return False
        
        # This is unique
        self.seen_hashes.append(img_hash)
        return True
    
    def calculate_scene_change(self, frame1, frame2):
        """Calculate MSE between two frames"""
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        mse = np.mean((gray1.astype(float) - gray2.astype(float)) ** 2)
        return mse
    
    def save_slide(self, frame, timestamp):
        """Save a valid slide"""
        filename = f"{self.video_name}_slide_{self.slide_count:04d}.png"
        filepath = self.output_dir / filename
        cv2.imwrite(str(filepath), frame)
        self.saved_slides.append(str(filepath))
        self.slide_count += 1
        return filepath
    
    def extract_slides(self):
        """Main extraction pipeline"""
        print("=" * 70)
        print("🎯 SMART SLIDE EXTRACTOR")
        print("   Filters out faces, keeps only presentation slides")
        print("=" * 70)
        
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            print(f"❌ Cannot open video: {self.video_path}")
            return []
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps
        
        print(f"\n📹 Video: {self.video_path}")
        print(f"   FPS: {fps:.2f} | Frames: {total_frames} | Duration: {duration/60:.1f} min")
        print(f"   Sampling every {SAMPLE_INTERVAL} frames ({SAMPLE_INTERVAL/fps:.2f}s)")
        print(f"\n📁 Output: {self.output_dir}")
        print("-" * 70)
        
        # Read first frame
        ret, prev_frame = cap.read()
        if not ret:
            print("❌ Cannot read video frames")
            return []
        
        # Statistics
        stats = {
            'frames_checked': 0,
            'scene_changes': 0,
            'face_filtered': 0,
            'not_slide_like': 0,
            'duplicates': 0,
            'saved': 0
        }
        
        frame_count = 0
        
        # Progress bar
        pbar = tqdm(total=total_frames, desc="Scanning", unit="frames")
        
        while True:
            ret, current_frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            pbar.update(1)
            
            # Only check at sample intervals
            if frame_count % SAMPLE_INTERVAL != 0:
                continue
            
            stats['frames_checked'] += 1
            timestamp = frame_count / fps
            
            # Step 1: Check for scene change
            scene_diff = self.calculate_scene_change(prev_frame, current_frame)
            if scene_diff < SCENE_CHANGE_THRESHOLD:
                continue  # No significant change
            
            stats['scene_changes'] += 1
            prev_frame = current_frame.copy()
            
            # Step 2: Filter out frames with faces
            if self.has_significant_faces(current_frame):
                stats['face_filtered'] += 1
                continue
            
            # Step 3: Check if it looks like a slide
            if not self.is_slide_like(current_frame):
                stats['not_slide_like'] += 1
                continue
            
            # Step 4: Check for duplicates
            if not self.is_unique_slide(current_frame):
                stats['duplicates'] += 1
                continue
            
            # Save this slide!
            filepath = self.save_slide(current_frame, timestamp)
            stats['saved'] += 1
            tqdm.write(f"   ✅ Slide {self.slide_count}: {filepath.name} @ {timestamp:.1f}s")
        
        pbar.close()
        cap.release()
        
        # Print statistics
        print("\n" + "=" * 70)
        print("📊 EXTRACTION STATISTICS")
        print("-" * 70)
        print(f"   Frames sampled:    {stats['frames_checked']:,}")
        print(f"   Scene changes:     {stats['scene_changes']:,}")
        print(f"   Filtered (faces):  {stats['face_filtered']:,}")
        print(f"   Filtered (not slide): {stats['not_slide_like']:,}")
        print(f"   Filtered (duplicates): {stats['duplicates']:,}")
        print(f"   ✅ SLIDES SAVED:   {stats['saved']}")
        print("=" * 70)
        
        return self.saved_slides
    
    def create_pdf(self):
        """Create PDF from extracted slides"""
        if not self.saved_slides:
            print("⚠️  No slides to create PDF from")
            return None
        
        print(f"\n📄 Creating PDF from {len(self.saved_slides)} slides...")
        
        # Sort slides by number
        self.saved_slides.sort()
        
        pdf_path = self.output_dir / f"{self.video_name}_slides.pdf"
        
        try:
            with open(pdf_path, "wb") as f:
                f.write(img2pdf.convert(self.saved_slides))
            print(f"   ✅ PDF created: {pdf_path}")
            return pdf_path
        except Exception as e:
            print(f"   ❌ PDF creation failed: {e}")
            return None


def main():
    # Get video path
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
    else:
        # Default to the video in current directory
        video_files = list(Path('.').glob('*.mp4')) + list(Path('.').glob('*.MP4'))
        if video_files:
            video_path = str(video_files[0])
            print(f"Found video: {video_path}")
        else:
            print("Usage: python smart_slide_extractor.py <video_path>")
            return
    
    if not os.path.exists(video_path):
        print(f"❌ Video not found: {video_path}")
        return
    
    # Extract slides
    extractor = SmartSlideExtractor(video_path)
    slides = extractor.extract_slides()
    
    if slides:
        # Create PDF
        extractor.create_pdf()
        print(f"\n🎉 Done! {len(slides)} slides extracted to: {extractor.output_dir}")
    else:
        print("\n⚠️  No slides were extracted. Try adjusting thresholds.")


if __name__ == "__main__":
    main()
