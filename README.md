# Retrieval-Augmented Multimodal Story Generation for Arabic Image-Based Storytelling

This repository contains the practical implementation of a Master's thesis project focused on Arabic image-based storytelling. The system uses real images, extracts visual information from each image, adds emotion labels, retrieves similar examples using FAISS, and generates Arabic stories using a retrieval-augmented generation pipeline.

## Project Description

The goal of this project is to generate simple Arabic stories from images. Instead of depending only on a single image caption, the system follows a multi-stage pipeline:

Image → Visual Elements Extraction → Emotion Labeling → Story Generation → Cleaning → Retrieval Index → RAG-based Final Story Generation → Evaluation

This design helps the model produce stories that are more related to the image, more fluent in Arabic, and more suitable for children or simple Arabic storytelling tasks.

## Dataset

The dataset used in this project is a custom Arabic image-story dataset prepared for the thesis.

### Dataset Name

Arabic Image-Based Storytelling Dataset

### Dataset Content

The dataset contains around 10,000 real images. For each image, the project builds or stores:

- Image file name or image path
- Visual caption generated from the image
- Extracted visual elements or objects
- Emotion label related to the image/story context
- Generated Arabic story
- Cleaned Arabic story text
- Train, validation, and test split information

### Main Dataset Files

| File | Description |
|---|---|
| `elements.jsonl` | Contains extracted visual elements and captions from images. |
| `elements_with_emotion.jsonl` | Contains the visual elements after adding emotion labels. |
| `dataset_clean_v2.jsonl` | Main cleaned dataset containing images, elements, emotions, and Arabic stories. |
| `eval_20_results.csv` | Human/manual evaluation results for 20 test images. |
| `eval_20_results.jsonl` | Evaluation results in JSONL format. |
| `rag_demo_output.json` | Example output from the RAG-based story generation demo. |

> Note: Large datasets, model checkpoints, and generated artifacts may not be uploaded directly to GitHub if they exceed GitHub file size limits. Use Google Drive, Hugging Face Datasets, Zenodo, or another academic storage link for large files.

## Repository Structure

```text
FINAL/
│
├── data/
│   └── Dataset files and image data.
│
├── model/
│   └── Trained retrieval model or model-related files.
│
├── checkpoints/
│   └── Saved checkpoints during training.
│
├── artifacts/
│   └── Generated outputs, logs, and saved intermediate results.
│
├── venv/
│   └── Local Python virtual environment. This folder should not be uploaded to GitHub.
│
├── _pycache_/
│   └── Python cache files. This folder should not be uploaded to GitHub.
│
├── .vscode/
│   └── VS Code settings. Optional.
│
├── 1_extract_elements_batch_resume.py
├── 1b_add_emotion_resume.py
├── 2_generate_stories_with_emotion.py
├── 2a_quality_check.py
├── 2b_regenerate_clean_stories_fast.py
├── 2b_regenerate_clean_stories.py
├── 3_clean_and_split_dataset.py
├── 3b_clean_story_texts.py
├── 4_train_retriever.py
├── 5_build_faiss_index.py
├── 6_image_to_story_demo.py
├── 7_eval_20_images.py
├── checkdata.py
├── download_openimages_10k.py
├── export_images.py
├── make_persistent.py
├── rename_images.py
├── README.md
└── requirements.txt
```

## File Descriptions

### `download_openimages_10k.py`

Downloads around 10,000 real images from Open Images or prepares the image collection used in the project.

### `rename_images.py`

Renames image files into a clean and consistent naming format. This helps avoid errors caused by long, duplicated, or irregular file names.

### `export_images.py`

Exports or copies selected images to a target folder for processing, testing, or demo use.

### `1_extract_elements_batch_resume.py`

Extracts visual captions and visual elements from images using a vision-language model such as BLIP. The script supports resume mode, so if the process stops, it can continue from the last processed image.

### `1b_add_emotion_resume.py`

Adds emotion labels to the extracted visual elements or generated story context. It also supports resume mode.

### `2_generate_stories_with_emotion.py`

Generates Arabic stories using the extracted visual elements and emotion labels. The goal is to create image-related Arabic stories.

### `2a_quality_check.py`

Checks the quality of generated stories. It can be used to detect empty stories, very short stories, repeated text, or stories that are not suitable for the dataset.

### `2b_regenerate_clean_stories.py`

Regenerates weak or problematic stories and produces cleaner story outputs.

### `2b_regenerate_clean_stories_fast.py`

A faster version of the regeneration script. It is useful when many stories need to be corrected quickly.

### `3_clean_and_split_dataset.py`

Cleans the final dataset and splits it into training, validation, and testing sets.

### `3b_clean_story_texts.py`

Cleans Arabic story text by removing unwanted symbols, fixing formatting issues, and preparing stories for training or retrieval.

### `4_train_retriever.py`

Trains the retrieval model. The retriever learns to match image elements or text queries with similar story examples.

### `5_build_faiss_index.py`

Builds a FAISS index from the trained retrieval embeddings. This allows fast similarity search during the RAG stage.

### `6_image_to_story_demo.py`

Runs the final image-to-story demo. It takes an image, extracts its elements, retrieves similar stories using FAISS, and generates a final Arabic story.

### `7_eval_20_images.py`

Evaluates the system on 20 test images. The evaluation can include relevance, fluency, simplicity, and hallucination level.

### `checkdata.py`

Checks dataset files and verifies that required fields exist.

### `make_persistent.py`

Copies or prepares important files to make the project easier to run again later.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git
cd YOUR_REPOSITORY_NAME
```

### 2. Create a virtual environment

On Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

On Linux or macOS:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install requirements

```bash
pip install -r requirements.txt
```

If `requirements.txt` is not ready yet, install the main libraries manually:

```bash
pip install torch torchvision transformers sentence-transformers faiss-cpu pandas numpy tqdm pillow scikit-learn
```

## How to Run the Project

### Step 1: Download or prepare images

```bash
python download_openimages_10k.py
```

### Step 2: Rename images

```bash
python rename_images.py
```

### Step 3: Extract visual elements

```bash
python 1_extract_elements_batch_resume.py
```

Output:

```text
elements.jsonl
```

### Step 4: Add emotion labels

```bash
python 1b_add_emotion_resume.py
```

Output:

```text
elements_with_emotion.jsonl
```

### Step 5: Generate Arabic stories

```bash
python 2_generate_stories_with_emotion.py
```

### Step 6: Check story quality

```bash
python 2a_quality_check.py
```

### Step 7: Regenerate weak stories

```bash
python 2b_regenerate_clean_stories.py
```

or use the faster version:

```bash
python 2b_regenerate_clean_stories_fast.py
```

### Step 8: Clean and split the dataset

```bash
python 3_clean_and_split_dataset.py
```

Output:

```text
dataset_clean_v2.jsonl
train / val / test splits
```

### Step 9: Train the retriever

```bash
python 4_train_retriever.py
```

### Step 10: Build the FAISS index

```bash
python 5_build_faiss_index.py
```

### Step 11: Run the image-to-story demo

```bash
python 6_image_to_story_demo.py
```

### Step 12: Evaluate the system

```bash
python 7_eval_20_images.py
```

Output:

```text
eval_20_results.csv
eval_20_results.jsonl
```

## Example Pipeline

```text
Input Image
   ↓
BLIP Captioning and Visual Element Extraction
   ↓
Emotion Labeling
   ↓
Arabic Story Generation
   ↓
Story Cleaning and Dataset Preparation
   ↓
Retriever Training
   ↓
FAISS Similarity Search
   ↓
RAG Prompt Construction
   ↓
Final Arabic Story
```

## Evaluation

The project uses manual/human evaluation on a sample of 20 images. The main evaluation criteria are:

| Criterion | Description |
|---|---|
| Relevance | How related the generated story is to the image. |
| Fluency | How natural and readable the Arabic story is. |
| Simplicity | How suitable the story is for simple Arabic storytelling. |
| Hallucination | How much unrelated or invented content appears in the story. Lower is better. |

## Notes for Researchers

This repository is part of a Master's thesis project. The code is written for research and experimentation. Some paths inside the scripts may need to be changed depending on the local machine or dataset location.

Before running the code, check:

- Dataset path
- Image folder path
- Model checkpoint path
- FAISS index path
- Output file paths

## Suggested Citation

If you use this work or dataset, please cite it as:

```bibtex
@mastersthesis{shaban2026arabicstorytelling,
  author  = {Ahmad Shaban},
  title   = {Retrieval-Augmented Multimodal Story Generation for Arabic Image-Based Storytelling},
  school  = {An-Najah National University},
  year    = {2026}
}
```

## License

This project is prepared for academic research purposes. Please contact the author before using the dataset or code for commercial purposes.

## Author

Ahmad Shaban  
Master's Thesis Project  
An-Najah National University
