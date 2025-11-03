# LeG-EKG:link prediction model for electromechanical equipment KG

## Directory Structure

The main directory and file structure of the project are as follows:

```
LeG-EKG/
├── dataset/           # datasets
├── llm_model/         # llm encoder
├── checkpoints/       # model save path
├── main.py            # training
├── models.py          # models
├── layers.py          # layers
├── preprocess.py      # dataset preprocess
├── create_batch.py    # batchsize construction
├── utils.py           # tools function
└── README.md          # readme
```

### Environment

```bash
pip install -r requirements.txt
```

## Usage

### 1.Clone this repository from GitHub.

### 2.Dataset construction

```bash
python create_dataset_files.py
```

### 3.Llm text encoder

```bash
python qwen_encoder.py
```

### 4.Training

```bash
python main.py
```