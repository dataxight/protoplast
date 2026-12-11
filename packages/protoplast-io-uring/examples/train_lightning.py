"""The same classifier with Lightning, on one GPU: the loader is passed where a DataLoader would go.

    python train_lightning.py /data/tahoe/plate10.h5ad
"""
import sys

import lightning.pytorch as pl
import torch
from torch import nn

from protoplast.io_uring_reader import H5ad, Loader

LABEL = "cell_line"


class Classifier(pl.LightningModule):
    def __init__(self, n_genes, n_classes):
        super().__init__()
        self.net = nn.Linear(n_genes, n_classes)

    def training_step(self, batch, batch_idx):
        x, obs, cells = batch                               # already on the GPU
        loss = nn.functional.cross_entropy(self.net(x), obs[LABEL].long())
        self.log("loss", loss, prog_bar=True, batch_size=len(cells))
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=1e-3)


h = H5ad(sys.argv[1], obs=[LABEL])
train = Loader(h, batch_size=256, normalize=1e4, drop_last=True)
model = Classifier(h.n_genes, len(h.categories[LABEL]))
trainer = pl.Trainer(accelerator="gpu", devices=1, max_epochs=1, limit_train_batches=1000,
                     logger=False, enable_checkpointing=False)
trainer.fit(model, train_dataloaders=train)
print("final loss", float(trainer.callback_metrics["loss"]))
