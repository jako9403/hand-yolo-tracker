EXAMPLE DATASET FOLDER
=====================

This is a ready-made folder structure for YOLO training.
Drop your files into the right subfolders:

  images/train/   <-- training images (.jpg or .png)
  images/val/     <-- validation images (10-20% of total)

  labels/train/   <-- label .txt files matching train images
  labels/val/     <-- label .txt files matching val images

LABEL FORMAT (one line per object in the image):
  <class_id> <x_center> <y_center> <width> <height>

  - class_id: 0-based index matching the names in the .yaml
  - x_center, y_center, width, height: 0.0 to 1.0 relative to image size

EXAMPLE:
  If your image is "ace_spades_001.jpg" (640x480) and the card is at
  pixel (200, 150) with size 100x140, the label file
  "ace_spades_001.txt" would contain:
    0 0.3125 0.3125 0.15625 0.29167

  (200/640=0.3125, 150/480=0.3125, 100/640=0.15625, 140/480=0.29167)

Then open the dashboard, pick Custom Object, browse to
datasets/example_cards.yaml, and hit Start Training.
