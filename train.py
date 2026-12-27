import logging
import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig
import os
import torch
from torch.optim import AdamW, lr_scheduler
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from tqdm import tqdm
from millify import millify


def evaluate(model, valid_loader, device):
    model.eval()
    model.to(device)
    
    all_predictions = []
    all_labels = []
    total_loss = 0.0
    
    with torch.no_grad():    
        for images, labels in tqdm(valid_loader, desc="Evaluating", leave=False):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images, labels)
            loss = outputs.loss * images.size(0) 
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.logits, 1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    
    avg_loss = total_loss / len(all_labels)
    
    accuracy = accuracy_score(all_labels, all_predictions)
    recall = recall_score(all_labels, all_predictions, average='macro', zero_division=0)
    precision = precision_score(all_labels, all_predictions, average='macro', zero_division=0)
    f1 = f1_score(all_labels, all_predictions, average='macro', zero_division=0)
    
    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "recall": recall,
        "precision": precision,
        "f1_score": f1
    }


def build_scheduler(optimizer, num_training_steps, warmup_steps):
    scheduler = lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[
            lr_scheduler.LinearLR(optimizer, start_factor=1e-6, end_factor=1.0, total_iters=warmup_steps),
            lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_training_steps - warmup_steps)
        ],
        milestones=[warmup_steps]
    )
    return scheduler


def count_parameters(model):
    return millify(sum(p.numel() for p in model.parameters() if p.requires_grad), precision=3)


@hydra.main(config_path="conf", config_name="main", version_base="1.3")
def main(cfg: DictConfig) -> None:
    
    device = cfg.training.device
    batch_size = cfg.training.batch_size
    num_epochs = cfg.training.num_epochs
    learning_rate = cfg.training.learning_rate
    weight_decay = cfg.training.weight_decay
    gradient_accumulation_steps = cfg.training.grad_accumulation_steps
    gradient_clipping = cfg.training.gradient_clipping
    warmup_ratio = cfg.training.warmup_ratio
    eval_every_n_steps = cfg.training.eval_every_n_steps
    log_interval = cfg.logging.log_interval
    
    logger = logging.getLogger(__name__)
    
    logger.info(f"Starting ViT training")
    
    train_data = instantiate(cfg.data.train)
    valid_data = instantiate(cfg.data.valid)
    
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=4)
    valid_loader = DataLoader(valid_data, batch_size=batch_size, shuffle=False, num_workers=4)
    
    model = instantiate(cfg.model).train()
    model = model.to(device)
    
    logger.info(f"Training on device: {device}")
    logger.info(f"Model: {cfg.model.name} with {count_parameters(model)} trainable parameters.")
    logger.info(f"Num training samples: {len(train_data)}, Num validation samples: {len(valid_data)}")
    logger.info(f"Batch size: {batch_size}, Num epochs: {num_epochs}, Learning rate: {learning_rate}, "
                f"Weight decay: {weight_decay}, Gradient accumulation steps: {gradient_accumulation_steps}, Gradient clipping: {gradient_clipping}, Warmup ratio: {warmup_ratio}, "
                f"Eval every n steps: {eval_every_n_steps}, Log interval: {log_interval}")

    num_iterations = len(train_loader)
    num_training_steps = num_epochs * (num_iterations // gradient_accumulation_steps)
    warmup_steps = int(num_training_steps * warmup_ratio)
    
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = build_scheduler(optimizer, num_training_steps, warmup_steps)
    
    for epoch in tqdm(range(num_epochs), desc="Epochs", leave=False):                
        for batch_idx, (images, labels) in tqdm(enumerate(train_loader), desc="Training", total=num_iterations, leave=False):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images, labels)
            loss = outputs.loss
            
            loss = loss / gradient_accumulation_steps
            loss.backward()
            
            if (batch_idx + 1) % log_interval == 0 or (batch_idx + 1) == num_iterations:
                logger.info(f"Epoch [{epoch+1:02d}/{num_epochs:02d}], Step [{batch_idx+1:05d}/{num_iterations:05d}], Loss: {outputs.loss.item():.4f}")
            
            if (batch_idx + 1) % gradient_accumulation_steps == 0 or (batch_idx + 1) == num_iterations:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=gradient_clipping)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            
            if (batch_idx + 1) % eval_every_n_steps == 0 or (batch_idx + 1) == num_iterations:
                metrics = evaluate(model, valid_loader, device)
                logger.info(f"Epoch [{epoch+1:02d}/{num_epochs:02d}], Step [{batch_idx+1:05d}/{num_iterations:05d}], "
                           f"Loss: {metrics['loss']:.4f}, Accuracy: {metrics['accuracy']:.4f}, "
                           f"Recall: {metrics['recall']:.4f}, Precision: {metrics['precision']:.4f}, "
                           f"F1 Score: {metrics['f1_score']:.4f}")
                model.train()


if __name__ == "__main__":
    main()



