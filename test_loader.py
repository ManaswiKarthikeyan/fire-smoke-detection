from data_processing.dataloader import get_loaders

if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_loaders()

    for images, labels in train_loader:
        print(images.shape, labels.shape)
        break
