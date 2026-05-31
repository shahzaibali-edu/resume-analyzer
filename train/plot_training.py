"""
Run this once to generate training curve charts for your report.
Uses the metrics printed during training — no retraining needed.
"""
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

epochs          = [1, 2, 3, 4, 5]
train_loss      = [0.6086, 0.2193, 0.0524, 0.0135, 0.0096]
val_loss        = [0.3904, 0.0838, 0.0894, 0.0928, 0.0878]
val_f1          = [0.8000, 0.9412, 0.9697, 0.9697, 0.9697]
val_precision   = [0.6957, 0.9412, 1.0000, 1.0000, 1.0000]
val_recall      = [0.9412, 0.9412, 0.9412, 0.9412, 0.9412]
val_accuracy    = [0.9344, 0.9836, 0.9918, 0.9918, 0.9918]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("DistilBERT Quantification Classifier — Training Results", fontsize=13, fontweight='bold')

# ── Loss curves ──────────────────────────────────────────────────────────────
axes[0].plot(epochs, train_loss, 'o-', color='#7c3aed', linewidth=2, label='Train Loss')
axes[0].plot(epochs, val_loss,   's--', color='#4f46e5', linewidth=2, label='Val Loss')
axes[0].axvline(x=3, color='#4ade80', linestyle=':', linewidth=1.5, label='Best epoch (3)')
axes[0].set_title("Loss per Epoch")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()
axes[0].set_xticks(epochs)
axes[0].grid(True, alpha=0.3)

# ── Validation metrics ───────────────────────────────────────────────────────
axes[1].plot(epochs, val_f1,        'o-',  color='#4ade80', linewidth=2, label='F1 (quantified)')
axes[1].plot(epochs, val_precision, 's--', color='#facc15', linewidth=2, label='Precision')
axes[1].plot(epochs, val_recall,    '^:',  color='#f87171', linewidth=2, label='Recall')
axes[1].plot(epochs, val_accuracy,  'D-',  color='#94a3b8', linewidth=1.5, label='Accuracy')
axes[1].axvline(x=3, color='#4ade80', linestyle=':', linewidth=1.5, label='Best epoch (3)')
axes[1].set_title("Validation Metrics per Epoch")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Score")
axes[1].set_ylim(0.6, 1.05)
axes[1].legend(fontsize=8)
axes[1].set_xticks(epochs)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("training_curves.png", dpi=150, bbox_inches='tight')
print("Saved: training_curves.png")