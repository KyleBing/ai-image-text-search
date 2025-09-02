# Image Text Search App

This app allows you to search for specific text within images and locate where that text appears. It combines OCR (Optical Character Recognition) with CLIP-based image understanding for powerful image search capabilities.

## Features

- **Text Search**: Find images containing specific words or phrases
- **Text Location**: Get the exact coordinates where text appears in images
- **Visual Highlighting**: Automatically highlight detected text with bounding boxes
- **Image Description Search**: Search images by description using AI
- **Multi-language Support**: Supports English and Chinese text detection
- **Confidence Scoring**: Filter results by OCR confidence level
- **Smart Caching**: Automatically caches processed data for faster subsequent runs
- **Change Detection**: Only reprocesses images that have been modified

## Installation

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

2. Create an `images` folder in the same directory and place your images there.

## Usage

Run the app:
```bash
python deepseek.py
```

### Search Commands

1. **Search for specific text in images:**
   ```
   text: hello world
   ```
   This will find all images containing "hello world" and show you exactly where the text appears.

2. **Search by image description:**
   ```
   desc: a cat sitting on a chair
   ```
   This uses AI to find images that match your description.

3. **Cache management commands:**
   ```
   cache info          - Show cache information and status
   cache clear         - Clear all cached data
   cache reprocess     - Force reprocessing of all images
   ```

4. **Exit the app:**
   ```
   exit
   ```

## Caching System

The app uses an intelligent caching system to improve performance:

- **First Run**: Processes all images and extracts features/text (may take several minutes)
- **Subsequent Runs**: Loads cached data instantly (usually under 5 seconds)
- **Smart Updates**: Only reprocesses images that have been modified
- **Cache Files**: 
  - `image_cache.pkl` - Stores image paths, vectors, text, and metadata
  - `faiss_index.bin` - Stores the FAISS search index

### When Cache is Used vs. Regenerated

**Cache is used when:**
- Cache files exist and are valid
- All cached images still exist
- No image files have been modified

**Cache is regenerated when:**
- Cache files are missing or corrupted
- New images are added to the folder
- Existing images are modified
- Cache is manually cleared

### Cache Management

- **`cache info`**: Check cache status, file counts, and detect changed files
- **`cache clear`**: Remove all cached data (images will be reprocessed next time)
- **`cache reprocess`**: Force complete reprocessing of all images

## How It Works

1. **Text Extraction**: Uses EasyOCR to detect and extract text from all images in the `images` folder
2. **Feature Extraction**: Uses CLIP to generate semantic vectors for each image
3. **Caching**: Stores all processed data for future use
4. **Search**: When you search for text, it finds matches and returns the exact location
5. **Visualization**: Creates highlighted versions of images showing where the searched text appears

## Output

- **Console Results**: Shows image names, detected text, confidence scores, and text coordinates
- **Highlighted Images**: Saves new images with red bounding boxes around detected text
- **File Naming**: Highlighted images are saved as `highlighted_<original_filename>`

## Performance

- **First Run**: Depends on number of images (typically 1-5 minutes for 100 images)
- **Subsequent Runs**: Very fast (usually under 5 seconds)
- **Memory Usage**: Cached data is loaded into memory for fast searching
- **Storage**: Cache files typically 10-50 MB depending on image count

## Supported Image Formats

- JPG/JPEG
- PNG
- WebP

## Supported Languages

- English
- Chinese (Simplified)

## Tips

- Place images in the `images` folder before running the app
- Use `text:` prefix for exact text searches
- Use `desc:` prefix for semantic image searches
- Use `cache info` to check if your images are up to date
- Use `cache reprocess` if you want to update the AI models or reprocess all images
- Higher confidence scores indicate more reliable text detection
- The app automatically handles new and modified images

## Example Search Results

```
Found 2 results:
--------------------------------------------------
1. Image: document1.jpg
   Text: 'Hello World'
   Confidence: 0.95
   Location: [[100, 50], [200, 50], [200, 80], [100, 80]]
   Highlighted image saved as: highlighted_document1.jpg

2. Image: sign2.png
   Text: 'Hello World'
   Confidence: 0.87
   Location: [[150, 100], [250, 100], [250, 130], [150, 130]]
   Highlighted image saved as: highlighted_sign2.png
```

## Example Cache Information

```
=== Cache Information ===
Images cached: 25
Cache created: 2024-01-15T14:30:22.123456
Cache file size: 15.2 KB
Index file size: 8.7 KB
All cached files are up to date
``` 