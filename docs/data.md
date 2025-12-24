# Data Format Specification

## Image Data

### Modern Images
- **Format**: JPEG, PNG
- **Resolution**: Variable (will be resized to config size)
- **Color**: RGB
- **Quality**: High-resolution, good lighting

### Historical Images
- **Format**: JPEG, PNG, TIFF
- **Resolution**: Variable (often lower)
- **Color**: Grayscale or faded RGB
- **Quality**: May have noise, scratches, low contrast

## Annotation Format

Annotations are stored as JSON files with one file per image.

### Schema

```json
{
  "image_name": "string",       // Filename of the image
  "width": integer,             // Image width in pixels
  "height": integer,            // Image height in pixels
  "count": integer,             // Total number of turkeys
  "boxes": [[x1, y1, x2, y2]], // Bounding boxes (optional)
  "labels": [integer],          // Class labels (optional)
  "metadata": {                 // Optional metadata
    "source": "string",
    "date": "string",
    "quality": "modern|historical"
  }
}
```

### Example

```json
{
  "image_name": "farm_001.jpg",
  "width": 1920,
  "height": 1080,
  "count": 12,
  "boxes": [
    [100, 200, 150, 280],
    [300, 250, 350, 330],
    ...
  ],
  "labels": [1, 1, 1, ...],
  "metadata": {
    "source": "Farm Dataset 2023",
    "date": "2023-05-15",
    "quality": "modern"
  }
}
```

## Directory Structure

```
data/
├── raw/
│   ├── modern/
│   │   ├── image001.jpg
│   │   ├── image002.jpg
│   │   └── ...
│   └── historical/
│       ├── historical001.jpg
│       ├── historical002.jpg
│       └── ...
├── processed/
│   ├── train/
│   ├── val/
│   └── test/
├── annotations/
│   ├── train/
│   │   ├── image001.json
│   │   └── ...
│   ├── val/
│   │   └── ...
│   └── test/
│       └── ...
└── splits/
    ├── train.txt
    ├── val.txt
    └── test.txt
```

## Split Files

Split files contain one image filename per line:

```
image001.jpg
image002.jpg
image003.jpg
...
```

## Creating Annotations

### Manual Annotation
Use tools like:
- LabelImg
- CVAT
- VGG Image Annotator (VIA)

### Semi-Automatic Annotation
1. Train initial model on small labeled dataset
2. Run predictions on unlabeled images
3. Manually correct predictions
4. Retrain with corrected labels
