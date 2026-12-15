import torch
from torch import nn
from pathlib import Path
import json
import time

def train_one_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    device
):
    model.train()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size

        predictions = torch.argmax(outputs, dim=1)

        correct_predictions += (predictions == labels).sum().item()
        total_samples += batch_size

    epoch_loss = running_loss / total_samples
    epoch_accuracy = 100 * correct_predictions / total_samples

    return epoch_loss, epoch_accuracy


def validate_one_epoch(model, dataloader, criterion, device):
    model.eval()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size

            predictions = torch.argmax(outputs, dim=1)

            correct_predictions += (predictions == labels).sum().item()
            total_samples += batch_size

    epoch_loss = running_loss / total_samples
    epoch_accuracy = 100 * correct_predictions / total_samples

    return epoch_loss, epoch_accuracy


def fit(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    device,
    epochs,
    results_dir,
    scheduler=None
):
    if epochs < 1:
        raise ValueError("Epochs must be at least 1.")

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "learning_rate": []
    }

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = results_dir / "best_model.pth"

    best_val_loss = float("inf")
    best_val_accuracy = 0.0
    best_epoch = None

    start_time = time.perf_counter()

    for epoch in range(epochs):
        current_lr = optimizer.param_groups[0]["lr"]

        train_loss, train_accuracy = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device
        )

        val_loss, val_accuracy = validate_one_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device
        )

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)
        history["learning_rate"].append(current_lr)

        print(f"\nEpoch [{epoch + 1}/{epochs}]")

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_accuracy:.2f}%"
        )
        print(
            f"Val Loss:   {val_loss:.4f} | "
            f"Val Accuracy:   {val_accuracy:.2f}%"
        )
        print(f"Learning Rate: {current_lr:.6f}")

        if scheduler is not None:
            if isinstance(
                scheduler,
                torch.optim.lr_scheduler.ReduceLROnPlateau
            ):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_val_accuracy = val_accuracy
            best_epoch = epoch + 1

            checkpoint = {
                "epoch": best_epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": best_val_loss,
                "val_accuracy": best_val_accuracy
            }

            if scheduler is not None:
                checkpoint["scheduler_state_dict"] = (
                    scheduler.state_dict()
                )

            torch.save(checkpoint, checkpoint_path)
            print("Best model checkpoint saved.")

    training_time = time.perf_counter() - start_time

    if best_epoch is None:
        raise RuntimeError("No valid checkpoint was saved.")

    with open(
        results_dir / "history.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(history, file, indent=4)

    summary = {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_accuracy": best_val_accuracy,
        "max_val_accuracy": max(history["val_accuracy"]),
        "final_train_loss": history["train_loss"][-1],
        "final_train_accuracy": history["train_accuracy"][-1],
        "final_val_loss": history["val_loss"][-1],
        "final_val_accuracy": history["val_accuracy"][-1],
        "total_parameters": sum(
            p.numel() for p in model.parameters()
        ),
        "trainable_parameters": sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        ),
        "training_time_seconds": round(training_time, 4)
    }

    with open(
        results_dir / "summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nTraining Summary")
    print("-" * 40)

    print(f"Best epoch: {best_epoch}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Corresponding accuracy: {best_val_accuracy:.2f}%")

    print(
        f"Maximum validation accuracy: "
        f"{summary['max_val_accuracy']:.2f}%"
    )

    print(f"Training time: {training_time:.2f} seconds")

    return history