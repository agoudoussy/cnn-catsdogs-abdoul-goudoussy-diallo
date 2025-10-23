import torch
from sklearn.metrics import precision_score, recall_score

def compute_metrics(y_true, y_pred):
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    return prec, rec

def save_checkpoint(path, model, optimizer, epoch, best_acc):
    torch.save({
        'epoch': epoch,
        'model_state': model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'best_acc': best_acc
    }, path)

def load_checkpoint(path, model, optimizer=None, device='cpu'):
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state'])
    if optimizer:
        optimizer.load_state_dict(checkpoint['optimizer_state'])
    return model, checkpoint['epoch'], checkpoint['best_acc']
