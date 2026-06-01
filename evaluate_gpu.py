"""
evaluate_gpu.py – Compute Recall@K and AP from saved pytorch_result.mat.

Runs on GPU for fast pairwise similarity computation.

Usage:
  python evaluate_gpu.py                      # uses cache/pytorch_result.mat
  python evaluate_gpu.py --result my_result.mat
"""
import argparse
import numpy as np
import scipy.io
import torch


def evaluate(qf, ql, gf, gl):
    score = torch.mm(gf, qf.view(-1, 1)).squeeze(1).cpu().numpy()
    index = np.argsort(score)[::-1]

    good_index = np.argwhere(gl == ql).flatten()
    junk_index = np.argwhere(gl == -1).flatten()

    return compute_mAP(index, good_index, junk_index)


def compute_mAP(index, good_index, junk_index):
    ap  = 0
    cmc = torch.IntTensor(len(index)).zero_()
    if good_index.size == 0:
        cmc[0] = -1
        return ap, cmc

    mask  = np.isin(index, junk_index, invert=True)
    index = index[mask]

    ngood     = len(good_index)
    mask_good = np.isin(index, good_index)
    rows_good = np.argwhere(mask_good).flatten()

    cmc[rows_good[0]:] = 1
    for i in range(ngood):
        d_recall   = 1.0 / ngood
        precision  = (i + 1) / (rows_good[i] + 1)
        old_prec   = i / rows_good[i] if rows_good[i] != 0 else 1.0
        ap        += d_recall * (old_prec + precision) / 2

    return ap, cmc


def run_eval(result_path='cache/pytorch_result.mat'):
    result = scipy.io.loadmat(result_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    query_feature   = torch.FloatTensor(result['query_f']).to(device)
    query_label     = result['query_label'][0]
    gallery_feature = torch.FloatTensor(result['gallery_f']).to(device)
    gallery_label   = result['gallery_label'][0]

    print(f'Query:   {query_feature.shape}')
    print(f'Gallery: {gallery_feature.shape}')

    CMC = torch.IntTensor(len(gallery_label)).zero_()
    ap  = 0.0
    valid_queries = 0

    for i in range(len(query_label)):
        ap_tmp, CMC_tmp = evaluate(
            query_feature[i], query_label[i],
            gallery_feature, gallery_label)
        if CMC_tmp[0] == -1:
            continue
        CMC += CMC_tmp
        ap  += ap_tmp
        valid_queries += 1

    if valid_queries == 0:
        raise RuntimeError('No valid queries found for evaluation.')

    CMC  = CMC.float() / valid_queries
    mAP  = ap / valid_queries * 100
    r5_idx = min(4, len(CMC) - 1)
    r10_idx = min(9, len(CMC) - 1)
    top1_idx = min(max(round(len(gallery_label) * 0.01), 0), len(CMC) - 1)

    print(f'Recall@1:   {CMC[0]*100:.2f}%')
    print(f'Recall@5:   {CMC[r5_idx]*100:.2f}%')
    print(f'Recall@10:  {CMC[r10_idx]*100:.2f}%')
    print(f'Recall@top1:{CMC[top1_idx]*100:.2f}%  (top-1% = rank {top1_idx})')
    print(f'AP:         {mAP:.2f}%')
    print()
    print(f'Recall@1:{CMC[0]*100:.2f} Recall@5:{CMC[r5_idx]*100:.2f} '
          f'Recall@10:{CMC[r10_idx]*100:.2f} Recall@top1:{CMC[top1_idx]*100:.2f} '
          f'AP:{mAP:.2f}')
    return CMC, mAP


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--result', default='cache/pytorch_result.mat', type=str)
    args = parser.parse_args()
    run_eval(args.result)
