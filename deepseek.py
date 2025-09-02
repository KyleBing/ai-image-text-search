import os
import numpy as np
import faiss
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import CLIPProcessor, CLIPModel
import easyocr
import cv2
import re
import pickle
import hashlib
from datetime import datetime

device = "cuda" if torch.cuda.is_available() else "cpu"

# Initialize CLIP model for image understanding
clip_model = CLIPModel.from_pretrained(
    "openai/clip-vit-base-patch32",
    use_safetensors=True
).to(device)

clip_processor = CLIPProcessor.from_pretrained(
    "openai/clip-vit-base-patch32"
)

# Initialize EasyOCR for text detection
reader = easyocr.Reader(['en', 'ch_sim'])  # English and Chinese Simplified

# Image directory and cache file
image_dir = "./images"
cache_file = "image_cache.pkl"
index_file = "faiss_index.bin"

def get_file_hash(filepath):
    """Get file hash to detect changes"""
    try:
        with open(filepath, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()
    except:
        return None

def load_cache():
    """Load cached image data if available"""
    if os.path.exists(cache_file) and os.path.exists(index_file):
        try:
            with open(cache_file, 'rb') as f:
                cache_data = pickle.load(f)
            
            # Load FAISS index
            index = faiss.read_index(index_file)
            
            print("Loaded cached data from previous session")
            return cache_data['image_paths'], cache_data['image_vectors'], cache_data['image_texts'], cache_data['file_hashes'], index
        except Exception as e:
            print(f"Error loading cache: {e}")
            return None, None, None, None, None
    return None, None, None, None, None

def save_cache(image_paths, image_vectors, image_texts, file_hashes, index):
    """Save processed image data to cache"""
    try:
        cache_data = {
            'image_paths': image_paths,
            'image_vectors': image_vectors,
            'image_texts': image_texts,
            'file_hashes': file_hashes,
            'timestamp': datetime.now().isoformat()
        }
        
        with open(cache_file, 'wb') as f:
            pickle.dump(cache_data, f)
        
        # Save FAISS index
        faiss.write_index(index, index_file)
        
        print("Cache saved successfully")
    except Exception as e:
        print(f"Error saving cache: {e}")

def process_images():
    """Process images and extract features/text"""
    print("Processing images and extracting text...")
    
    image_paths, image_vectors, image_texts, file_hashes = [], [], [], []
    
    # Get list of image files
    image_files = [f for f in os.listdir(image_dir) 
                   if f.lower().endswith((".jpg", ".png", ".jpeg", ".webp"))]
    
    if not image_files:
        print("No images found in the images directory")
        return [], [], [], []
    
    for i, fname in enumerate(image_files):
        path = os.path.join(image_dir, fname)
        print(f"Processing {i+1}/{len(image_files)}: {fname}")
        
        try:
            image = Image.open(path).convert("RGB")
            
            # Extract CLIP features
            inputs = clip_processor(images=image, return_tensors="pt").to(device)
            with torch.no_grad():
                vec = clip_model.get_image_features(**inputs).cpu().numpy()
            
            # Extract text using OCR
            image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            ocr_results = reader.readtext(image_cv)
            
            # Store text and bounding boxes
            text_info = []
            for (bbox, text, confidence) in ocr_results:
                if confidence > 0.5:  # Filter low confidence results
                    text_info.append({
                        'text': text,
                        'bbox': bbox,
                        'confidence': confidence
                    })
            
            # Get file hash for change detection
            file_hash = get_file_hash(path)
            
            image_paths.append(path)
            image_vectors.append(vec)
            image_texts.append(text_info)
            file_hashes.append(file_hash)
            
        except Exception as e:
            print(f"Error processing {fname}: {e}")
            continue
    
    return image_paths, image_vectors, image_texts, file_hashes

def check_cache_validity(cached_hashes):
    """Check if cached data is still valid"""
    if not cached_hashes:
        return False
    
    for i, path in enumerate(image_paths):
        if i >= len(cached_hashes):
            return False
        
        current_hash = get_file_hash(path)
        if current_hash != cached_hashes[i]:
            return False
    
    return True

# Initialize or load cached data
print("Initializing image search system...")

# Try to load from cache first
image_paths, image_vectors, image_texts, file_hashes, index = load_cache()

# Check if cache is valid
if image_paths is not None and check_cache_validity(file_hashes):
    print(f"Using cached data for {len(image_paths)} images")
else:
    print("Cache invalid or missing, processing images...")
    # Process images and create new cache
    image_paths, image_vectors, image_texts, file_hashes = process_images()
    
    if image_vectors:
        # Build FAISS index
        image_vectors = np.vstack(image_vectors)
        dim = image_vectors.shape[1]
        index = faiss.IndexFlatL2(dim)
        index.add(image_vectors)
        
        # Save to cache
        save_cache(image_paths, image_vectors, image_texts, file_hashes, index)
    else:
        print("No images were processed successfully")
        exit(1)

print(f"System ready with {len(image_paths)} images")

def search_by_text(query, top_k=5):
    """Search for images containing specific text"""
    results = []
    
    for i, text_info in enumerate(image_texts):
        for text_item in text_info:
            if query.lower() in text_item['text'].lower():
                results.append({
                    'image_path': image_paths[i],
                    'text': text_item['text'],
                    'bbox': text_item['bbox'],
                    'confidence': text_item['confidence']
                })
    
    # Sort by confidence
    results.sort(key=lambda x: x['confidence'], reverse=True)
    return results[:top_k]

def search_by_description(query, top_k=3):
    """Search for images based on description using CLIP"""
    inputs = clip_processor(text=[query], return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        q_vec = clip_model.get_text_features(**inputs).cpu().numpy()
    scores, idxs = index.search(q_vec, top_k)
    return [image_paths[i] for i in idxs[0]]

def highlight_text_in_image(image_path, bbox, output_path=None):
    """Highlight detected text in the image"""
    image = Image.open(image_path)
    draw = ImageDraw.Draw(image)
    
    # Convert bbox to integer coordinates
    bbox = [(int(x), int(y)) for x, y in bbox]
    
    # Draw bounding box
    draw.polygon(bbox, outline='red', width=3)
    
    # Add text label
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        font = ImageFont.load_default()
    
    # Calculate text position
    text_x = min(bbox[0][0], bbox[1][0], bbox[2][0], bbox[3][0])
    text_y = min(bbox[0][1], bbox[1][1], bbox[2][1], bbox[3][1]) - 25
    
    draw.text((text_x, text_y), "Text Found", fill='red', font=font)
    
    if output_path:
        image.save(output_path)
    
    return image

def display_search_results(results):
    """Display search results with text locations"""
    if not results:
        print("No results found.")
        return
    
    print(f"\nFound {len(results)} results:")
    print("-" * 50)
    
    for i, result in enumerate(results, 1):
        print(f"{i}. Image: {os.path.basename(result['image_path'])}")
        print(f"   Text: '{result['text']}'")
        print(f"   Confidence: {result['confidence']:.2f}")
        print(f"   Location: {result['bbox']}")
        print()
        
        # Create highlighted version
        output_path = f"highlighted_{os.path.basename(result['image_path'])}"
        highlight_text_in_image(result['image_path'], result['bbox'], output_path)
        print(f"   Highlighted image saved as: {output_path}")

def clear_cache():
    """Clear all cached data"""
    try:
        if os.path.exists(cache_file):
            os.remove(cache_file)
        if os.path.exists(index_file):
            os.remove(index_file)
        print("Cache cleared successfully")
        return True
    except Exception as e:
        print(f"Error clearing cache: {e}")
        return False

def force_reprocess():
    """Force reprocessing of all images"""
    print("Forcing reprocessing of all images...")
    global image_paths, image_vectors, image_texts, file_hashes, index
    
    # Clear existing cache
    clear_cache()
    
    # Reprocess images
    image_paths, image_vectors, image_texts, file_hashes = process_images()
    
    if image_vectors:
        # Build FAISS index
        image_vectors = np.vstack(image_vectors)
        dim = image_vectors.shape[1]
        index = faiss.IndexFlatL2(dim)
        index.add(image_vectors)
        
        # Save to cache
        save_cache(image_paths, image_vectors, image_texts, file_hashes, index)
        print(f"Reprocessed {len(image_paths)} images")
        return True
    else:
        print("No images were processed successfully")
        return False

def show_cache_info():
    """Show information about the current cache"""
    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'rb') as f:
                cache_data = pickle.load(f)
            
            print("\n=== Cache Information ===")
            print(f"Images cached: {len(cache_data['image_paths'])}")
            print(f"Cache created: {cache_data['timestamp']}")
            print(f"Cache file size: {os.path.getsize(cache_file) / 1024:.1f} KB")
            print(f"Index file size: {os.path.getsize(index_file) / 1024:.1f} KB")
            
            # Check if any files have changed
            changed_files = []
            for i, path in enumerate(cache_data['image_paths']):
                if os.path.exists(path):
                    current_hash = get_file_hash(path)
                    if current_hash != cache_data['file_hashes'][i]:
                        changed_files.append(os.path.basename(path))
            
            if changed_files:
                print(f"Changed files detected: {', '.join(changed_files)}")
            else:
                print("All cached files are up to date")
                
        except Exception as e:
            print(f"Error reading cache info: {e}")
    else:
        print("No cache found")

# Main search interface
def main():
    print("=== Image Text Search App ===")
    print("Commands:")
    print("1. 'text: <word>' - Search for specific text in images")
    print("2. 'desc: <description>' - Search by image description")
    print("3. 'cache info' - Show cache information")
    print("4. 'cache clear' - Clear cache")
    print("5. 'cache reprocess' - Force reprocessing of all images")
    print("6. 'exit' - Quit the app")
    print()
    
    while True:
        query = input("Enter search query: ").strip()
        
        if query.lower() in ["exit", "quit"]:
            break
        
        elif query == "cache info":
            show_cache_info()
        
        elif query == "cache clear":
            if clear_cache():
                print("Cache cleared. Images will be reprocessed on next run.")
        
        elif query == "cache reprocess":
            if force_reprocess():
                print("Reprocessing complete!")
        
        elif query.startswith("text:"):
            search_term = query[5:].strip()
            if search_term:
                print(f"Searching for text: '{search_term}'")
                results = search_by_text(search_term)
                display_search_results(results)
            else:
                print("Please enter a search term after 'text:'")
        
        elif query.startswith("desc:"):
            search_term = query[5:].strip()
            if search_term:
                print(f"Searching by description: '{search_term}'")
                results = search_by_description(search_term)
                print(f"\nFound {len(results)} similar images:")
                for i, path in enumerate(results, 1):
                    print(f"{i}. {os.path.basename(path)}")
            else:
                print("Please enter a description after 'desc:'")
        
        else:
            print("Please use 'text:', 'desc:', 'cache info', 'cache clear', 'cache reprocess', or type 'exit' to quit")

if __name__ == "__main__":
    main()
