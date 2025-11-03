import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm

def qwen_encoder(f_input, output):
    model_name = 'Qwen'

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)

    embeddings = []
    with open(f_input, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc = "Processing"):
            line = line.strip()
            if line:
                inputs = tokenizer(line, return_tensors='pt', padding=True, truncation=True)

                with torch.no_grad():
                    outputs = model(**inputs, output_hidden_states=True)

                last_hidden_state = outputs.last_hidden_state
                sentence_embedding_avg = last_hidden_state.mean(dim=1)
                embeddings.append(sentence_embedding_avg)

    embeddings = np.array(embeddings)
    np.save(output, embeddings)
    print(f"嵌入向量已保存，形状为: {embeddings.shape}")

if __name__ == '__main__':
    input_file = '../dataset/text.txt'
    output_file = '../dataset/qwen_embeddings.npy'  # 特征保存路径

    qwen_encoder(input_file, output_file)   #(1628, 1, 896)
