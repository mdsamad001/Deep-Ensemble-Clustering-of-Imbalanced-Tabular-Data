import numpy as np
import torch
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)

from evaluation_metrics import purity_score
from train_evaluate_pdk import BaseModule


class ImbalancedStudyModule(BaseModule):
    @torch.no_grad()
    def evaluate_final(self):
        """Evaluate clustering metrics using the final model weights."""
        self.eval()
        device = next(self.parameters()).device

        val_cluster_list = []
        val_label_list = []
        val_embs_list = []

        for batch in self.val_dataloader():
            x, y = batch
            if x.dim() > 2:
                x = x.reshape(x.size(0), -1)
            x = x.to(device)

            gates = self.gating_net.get_gates(x)
            ae_emb = self.encdec.encoder(x * gates)
            cluster_logits = self.clustering_head(ae_emb)
            y_hat = cluster_logits.argmax(dim=-1)

            val_cluster_list.append(y_hat.cpu())
            val_label_list.append(y.cpu())
            val_embs_list.append(ae_emb.cpu())

        cluster_mtx = torch.cat(val_cluster_list, dim=0)
        label_mtx = torch.cat(val_label_list, dim=0)
        y_true = label_mtx.numpy()
        y_pred = cluster_mtx.numpy()
        embs = torch.cat(val_embs_list, dim=0).numpy()

        _, _, acc = self.cluster_match(
            cluster_mtx,
            label_mtx,
            n_classes=label_mtx.max() + 1,
            print_result=False,
        )
        ari = adjusted_rand_score(y_true, y_pred)
        nmi = normalized_mutual_info_score(y_true, y_pred)
        purity = purity_score(y_true, y_pred)
        try:
            sil_score = silhouette_score(embs, y_pred)
        except Exception:
            sil_score = np.nan

        return {
            "acc": acc,
            "ari": ari,
            "nmi": nmi,
            "sil_score": sil_score,
            "purity_score": purity,
            "y_true": y_true,
            "y_pred": y_pred,
        }
