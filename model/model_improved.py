import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import numpy as np
import os
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns




# Configuration
DATA_DIR         = r"C:\Users\Lbundi\Desktop\CNN Doc\Data\6 Emotions for image classification"
IMG_SIZE         = (224, 224)
BATCH_SIZE       = 32
INITIAL_EPOCHS   = 10
FINE_TUNE_EPOCHS = 10

def main():

    
    # 1. Load training data
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )

    # 2. Load validation data
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )

    class_names = train_ds.class_names
    num_classes = len(class_names)
    print(f"Successfully loaded classes: {class_names}")

    # 3. Calculate Class Weights
    # Extract labels from the training dataset
    y_train = []
    for images, labels in train_ds.unbatch():
        y_train.append(labels.numpy())
    
    y_train = np.array(y_train)

    class_weights = compute_class_weight(
                        class_weight='balanced',
                        classes=np.unique(y_train),
                        y=y_train
                    )
    class_weight_dict = dict(enumerate(class_weights))
    print(f"Class Weights: {class_weight_dict}")

    # 4. Data Augmentation
    data_augmentation = tf.keras.Sequential([
                            layers.RandomFlip("horizontal"),
                            layers.RandomRotation(0.1),
                            layers.RandomZoom(0.1),
                        ])

    # 5. Base model: Pre-trained MobileNetV2
    base_model = tf.keras.applications.MobileNetV2(
                        input_shape=(224, 224, 3), 
                        include_top=False, 
                        weights='imagenet'
                    )
    base_model.trainable = False  # Freeze the pre-trained weights for the initial phase

    # 6. Assemble the custom model
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = data_augmentation(inputs)
    x = layers.Rescaling(1./127.5, offset=-1)(x) # Normalize to [-1, 1] for MobileNetV2
    x = base_model(x, training=False) # Ensure batchnorm stays in inference mode
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = tf.keras.Model(inputs, outputs)

    # Compile the model for initial training
    base_learning_rate = 0.001
    model.compile(
                        optimizer=tf.keras.optimizers.Adam(learning_rate=base_learning_rate),
                        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
                        metrics=['accuracy']
                    )

    # Callbacks
    early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    reduce_lr = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=2, min_lr=1e-6)

    # 7. Initial Training
    print("\n--- Starting Initial Phase Training (Transfer Learning) ---")
    history_initial = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=INITIAL_EPOCHS,
        class_weight=class_weight_dict,
        callbacks=[early_stop, reduce_lr]
    )

    # 8. Fine-Tuning Phase
    print("\n--- Unfreezing Base Model for Fine-Tuning ---")
    base_model.trainable = True

    # Let's freeze all layers except the top 50
    # MobileNetV2 has 154 layers total
    fine_tune_at = len(base_model.layers) - 50
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    # Recompile with a much lower learning rate
    model.compile(
        optimizer=tf.keras.optimizers.RMSprop(learning_rate=base_learning_rate / 10),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=['accuracy']
    )

    total_epochs =  INITIAL_EPOCHS + FINE_TUNE_EPOCHS

    history_fine = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=total_epochs,
        initial_epoch=history_initial.epoch[-1],
        class_weight=class_weight_dict,
        callbacks=[early_stop, reduce_lr]
    )

    # 9. Save the Model
    # Use .keras instead of .h5 as .h5 is considered legacy
    model_save_path = os.path.join(os.path.dirname(DATA_DIR), "..", "model", "emotion_classifier_improved.keras")
    model.save(model_save_path)
    print(f"\nModel saved locally to {model_save_path}")

    # 10. Evaluation 
    print("\nEvaluating model on validation data...")
    y_true = []
    y_pred = []

    for images, labels in val_ds:
        preds = model.predict(images, verbose=0)
        y_pred.extend(np.argmax(preds, axis=1))
        y_true.extend(labels.numpy())

    # Classification Report
    print("\n--- Classification Report (Improved Model) ---")
    print(classification_report(y_true, y_pred, target_names=class_names))

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='g', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix: Improved Emotion Classification')
    cm_path = os.path.join(os.path.dirname(DATA_DIR), "..", "model", "improved_confusion_matrix.png")
    plt.savefig(cm_path)
    print(f"Saved confusion matrix plot to {cm_path}")

if __name__ == "__main__":
    main()
