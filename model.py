import os
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split

# Define global class labels mapping
CLASSES = [chr(i) for i in range(ord('A'), ord('Z') + 1)] + [str(i) for i in range(10)]
NUM_CLASSES = len(CLASSES) # 36 classes: A-Z, 0-9

def build_model(input_shape=(224, 224, 3), num_classes=NUM_CLASSES):
    """
    Builds the CNN model architecture per requirements:
    - 3 Conv2D layers (32, 64, 128 filters) + ReLU + MaxPooling
    - Dropout (0.5)
    - Flatten + Dense layers
    - Output: 36 classes (softmax)
    """
    model = models.Sequential([
        # 1st Conv block
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        
        # 2nd Conv block
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # 3rd Conv block
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Flatten and Dense layers
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

def load_real_dataset(dataset_dir, target_size=(224, 224), test_split=0.2):
    """
    Loads real images from directory using ImageDataGenerator or manual file list.
    We read the image paths, resize them, normalize, and split 80% train, 20% test.
    """
    print(f"Scanning dataset from directory: {dataset_dir}...")
    X = []
    y = []

    for idx, class_name in enumerate(CLASSES):
        class_path = os.path.join(dataset_dir, class_name)
        if not os.path.exists(class_path):
            # Try lowercase just in case
            class_path = os.path.join(dataset_dir, class_name.lower())
            if not os.path.exists(class_path):
                print(f"Warning: Class directory for '{class_name}' not found at {class_path}.")
                continue

        print(f"Loading class: {class_name}...")
        for img_name in os.listdir(class_path):
            img_path = os.path.join(class_path, img_name)
            try:
                # Load image, resize, and normalize
                img = tf.keras.preprocessing.image.load_img(img_path, target_size=target_size)
                img_arr = tf.keras.preprocessing.image.img_to_array(img) / 255.0
                X.append(img_arr)
                y.append(idx)
            except Exception as e:
                print(f"Skipping corrupt/unreadable image {img_path}: {e}")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    
    if len(X) == 0:
        raise ValueError("No images found in the dataset directory. Check path structure.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_split, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test

def generate_mock_dataset(num_samples_per_class=10, target_size=(224, 224, 3)):
    """
    Generates synthetic random images for testing/verifying training flow.
    """
    print("Generating synthetic mock dataset for testing/verification...")
    num_samples = num_samples_per_class * NUM_CLASSES
    X = np.random.rand(num_samples, *target_size).astype(np.float32)
    y = np.repeat(np.arange(NUM_CLASSES), num_samples_per_class)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test

def train_and_save(X_train, X_test, y_train, y_test, epochs=10, batch_size=32, model_name='asl_model.h5'):
    """
    Compiles, trains, and saves the CNN model.
    """
    print(f"Training set size: {X_train.shape[0]} samples")
    print(f"Validation set size: {X_test.shape[0]} samples")
    
    model = build_model()
    model.summary()
    
    # Compile
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Train
    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
        ]
    )
    
    # Save the model
    model.save(model_name)
    print(f"Model saved successfully as '{model_name}'.")
    return model

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CNN model on ASL Alphabet Dataset")
    parser.add_argument('--dataset_dir', type=str, default=None, help="Path to ASL Alphabet dataset root directory")
    parser.add_argument('--mock', action='store_true', help="Use a generated synthetic mock dataset to verify pipeline")
    parser.add_argument('--epochs', type=int, default=10, help="Number of training epochs")
    parser.add_argument('--batch_size', type=int, default=32, help="Batch size for training")
    parser.add_argument('--output', type=str, default='asl_model.h5', help="Path to save trained model")
    
    args = parser.parse_args()

    if args.mock or args.dataset_dir is None:
        if args.dataset_dir is None:
            print("No --dataset_dir specified. Proceeding with synthetic mock dataset mode.")
        X_train, X_test, y_train, y_test = generate_mock_dataset(num_samples_per_class=10)
    else:
        try:
            X_train, X_test, y_train, y_test = load_real_dataset(args.dataset_dir)
        except Exception as e:
            print(f"Error loading dataset: {e}")
            print("Falling back to synthetic mock dataset for verification...")
            X_train, X_test, y_train, y_test = generate_mock_dataset(num_samples_per_class=5)

    train_and_save(X_train, X_test, y_train, y_test, epochs=args.epochs, batch_size=args.batch_size, model_name=args.output)
