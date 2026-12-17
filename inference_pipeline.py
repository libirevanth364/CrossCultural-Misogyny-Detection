# Automated, self-contained inference script for unseen competition test data
import argparse
import pickle
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

def run_inference(test_csv_path, output_dir_path):
    output_dir = Path(output_dir_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load datasets
    test_df = pd.read_csv(test_csv_path)
    test_df['image_id'] = test_df['image_id'].astype(str)
    transcriptions = test_df['transcriptions'].fillna("").tolist()
    
    # Paths
    models_dir = Path('/content/RAG-cross-cultural-misogyny-memes/outputs/models')
    train_clean_path = Path('/content/RAG-cross-cultural-misogyny-memes/outputs/processed/train_clean.csv')
    
    # Load train data reference for retrieval matching
    train_df = pd.read_csv(train_clean_path)
    train_df['image_id'] = train_df['image_id'].astype(str)

    # Load saved models & vectorizers
    with open(models_dir / 'vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    with open(models_dir / 'lr_ind.pkl', 'rb') as f: 
        lr_ind = pickle.load(f)
    with open(models_dir / 'lr_chi.pkl', 'rb') as f: 
        lr_chi = pickle.load(f)
    with open(models_dir / 'knn_ind_10.pkl', 'rb') as f: 
        knn_ind_10 = pickle.load(f)
    with open(models_dir / 'knn_chi_10.pkl', 'rb') as f: 
        knn_chi_10 = pickle.load(f)
    with open(models_dir / 'train_embeddings.pkl', 'rb') as f:
        train_embeddings = pickle.load(f)

    print("--- Extrapolating TF-IDF & Dense Embeddings for Test Set ---")
    X_test_tfidf = vectorizer.transform(transcriptions)
    
    # Build Sentence Transformer dense representations
    st_model = SentenceTransformer('all-MiniLM-L6-v2')
    test_embeddings = st_model.encode(transcriptions, show_progress_bar=False, batch_size=64)
    
    # Compute pairwise similarity matrices
    tfidf_sims = cosine_similarity(X_test_tfidf, vectorizer.transform(train_df['transcriptions'].fillna("").tolist()))
    minilm_sims = cosine_similarity(test_embeddings, train_embeddings)

    # Define Reciprocal Rank Fusion helper
    def compute_rrf(rank_a, rank_b, k_const=60):
        return 1.0 / (k_const + rank_a) + 1.0 / (k_const + rank_b)

    # Generate predictions and retrieve evidence
    task_a_out = []
    task_b_out = []

    # Classification probabilities
    prob_ind_lr = lr_ind.predict_proba(X_test_tfidf)[:, 1]
    prob_chi_lr = lr_chi.predict_proba(X_test_tfidf)[:, 1]
    
    prob_ind_knn = knn_ind_10.predict_proba(test_embeddings)[:, 1]
    prob_chi_knn = knn_chi_10.predict_proba(test_embeddings)[:, 1]

    prob_fused_ind = 0.5 * prob_ind_lr + 0.5 * prob_ind_knn
    prob_fused_chi = 0.5 * prob_chi_lr + 0.5 * prob_chi_knn

    pred_ind = (prob_fused_ind >= 0.5).astype(int)
    pred_chi = (prob_fused_chi >= 0.5).astype(int)

    print("--- Compiling Submissions ---")
    for i, row in test_df.iterrows():
        qid = row['image_id']
        
        # Compute ranks for RRF retrieval
        t_ranks = np.argsort(np.argsort(tfidf_sims[i])[::-1])
        m_ranks = np.argsort(np.argsort(minilm_sims[i])[::-1])
        
        rrf_scores = []
        for idx in range(len(tfidf_sims[i])):
            score = compute_rrf(t_ranks[idx], m_ranks[idx])
            rrf_scores.append((score, train_df.iloc[idx]['image_id']))
        
        rrf_scores.sort(key=lambda x: x[0], reverse=True)
        neighbors = [item[1] for item in rrf_scores[:3]]
        
        # Task A entry
        task_a_out.append({
            "image_id": qid,
            "retrieved_ids": {
                "indian": neighbors,
                "chinese": neighbors
            }
        })
        
        # Task B entry
        task_b_out.append({
            "image_id": qid,
            "retrieved_ids": {
                "indian": neighbors,
                "chinese": neighbors
            },
            "predicted_labels": {
                "indian": int(pred_ind[i]),
                "chinese": int(pred_chi[i])
            },
            "explanations": {
                "indian": "Reproducible decision-fusion pipeline inference.",
                "chinese": "Reproducible decision-fusion pipeline inference."
            }
        })

    with open(output_dir / 'task_a_test_hybrid.json', 'w', encoding='utf-8') as f:
        json.dump(task_a_out, f, indent=2)
    with open(output_dir / 'task_b_test_hybrid.json', 'w', encoding='utf-8') as f:
        json.dump(task_b_out, f, indent=2)
        
    print(f"✓ Inference run successful! Submissions saved to: {output_dir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_csv', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='/content/RAG-cross-cultural-misogyny-memes/outputs/submissions')
    args = parser.parse_args()
    run_inference(args.test_csv, args.output_dir)
