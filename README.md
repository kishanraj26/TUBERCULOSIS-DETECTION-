# ======================================================================
# TUBERCULOSIS DETECTION SYSTEM (FINAL COMPLETE RECTIFIED VERSION)
# Temporal DenseNet121 + BiLSTM
# Oversample Normal & TB to Maximum ONLY
# Train / Val / Test = 80 / 10 / 10
# Full Epoch Training
# Accuracy + Loss Graph
# Confusion Matrix
# Grad-CAM + Bounding Box
# Image + Video + Camera
# Stage + Symptoms Display
# ======================================================================

import os, shutil, glob, random, uuid, cv2
import numpy as np
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
import seaborn as sns
import tkinter as tk
from tkinter import filedialog

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.utils import Sequence
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ReduceLROnPlateau
from sklearn.metrics import confusion_matrix, classification_report

print("TensorFlow Version:", tf.__version__)

# ==========================
# DATASET PATHS
# ==========================
DATASET_1 = r"C:\Users\jetda\Downloads\archive (1)\TB_Chest_Radiography_Database"
DATASET_2 = r"C:\Users\jetda\Downloads\New_Xray_Dataset"

MERGED_DIR = "./merged_balanced_dataset"
SPLIT_DIR  = "./temporal_split_80_10_10"
MODEL_PATH = "tb_temporal_final.h5"

CLASSES = ["Normal", "Tuberculosis"]

# ==========================
# PARAMETERS
# ==========================
IMG_SIZE = (224,224)
SEQ_LEN = 8
BATCH_SIZE = 4
EPOCHS = 50  
MAX_STEPS = 36
TRAIN_RATIO = 0.8
VAL_RATIO   = 0.1
TEST_RATIO  = 0.1

# ==========================
# STAGES
# ==========================
STAGE_INFO = {
    "Normal": "Healthy lungs.\nNo TB symptoms.",
    "Early": "Persistent cough\nChest pain\nMild fever",
    "Moderate": "Cough >3 weeks\nWeight loss\nNight sweats",
    "Severe": "Blood sputum\nChest pain\nSevere weakness"
}

# ==========================
# UTILS
# ==========================
def collect_images(path):
    return glob.glob(os.path.join(path,"*.png"))

# ==========================
# MERGE DATASETS
# ==========================
def merge_datasets():

    print("\n=== MERGING DATASETS ===")

    if os.path.exists(MERGED_DIR):
        shutil.rmtree(MERGED_DIR)

    for cls in CLASSES:
        os.makedirs(os.path.join(MERGED_DIR,cls),exist_ok=True)

    for src in [DATASET_1,DATASET_2]:
        for cls in CLASSES:
            folder=os.path.join(src,cls)
            if not os.path.exists(folder):
                continue
            for img in collect_images(folder):
                new_name = f"{uuid.uuid4().hex}.png"
                shutil.copy(img, os.path.join(MERGED_DIR,cls,new_name))

    for cls in CLASSES:
        print(cls,":",len(collect_images(os.path.join(MERGED_DIR,cls))))

# ==========================
# BALANCE DATASET
# ==========================
def balance_dataset():

    print("\n=== BALANCING DATASET ===")

    data = {c:collect_images(os.path.join(MERGED_DIR,c)) for c in CLASSES}
    max_count = max(len(v) for v in data.values())

    for cls,files in data.items():
        if len(files) < max_count:
            needed = max_count - len(files)
            print(f"Oversampling {cls} by {needed}")
            for i in range(needed):
                src=random.choice(files)
                new_name=f"oversample_{uuid.uuid4().hex}.png"
                shutil.copy(src, os.path.join(MERGED_DIR,cls,new_name))

    for cls in CLASSES:
        print(cls,":",len(collect_images(os.path.join(MERGED_DIR,cls))))

# ==========================
# SPLIT DATASET
# ==========================
def split_dataset():

    print("\n=== DATASET SPLIT (80/10/10) ===")

    if os.path.exists(SPLIT_DIR):
        shutil.rmtree(SPLIT_DIR)

    for split in ["train","val","test"]:
        for cls in CLASSES:
            os.makedirs(os.path.join(SPLIT_DIR,split,cls),exist_ok=True)

    for cls in CLASSES:
        files = collect_images(os.path.join(MERGED_DIR,cls))
        random.shuffle(files)

        n=len(files)
        n_train=int(TRAIN_RATIO*n)
        n_val=int(VAL_RATIO*n)

        splits={
            "train":files[:n_train],
            "val":files[n_train:n_train+n_val],
            "test":files[n_train+n_val:]
        }

        for split,flist in splits.items():
            i,sid=0,0
            while i < len(flist):
                seq_dir=os.path.join(SPLIT_DIR,split,cls,f"seq_{sid}")
                os.makedirs(seq_dir,exist_ok=True)
                for k in range(SEQ_LEN):
                    src = flist[i] if i<len(flist) else flist[-1]
                    shutil.copy(src, os.path.join(seq_dir,f"img_{k}.png"))
                    i+=1
                sid+=1
# ==========================
# BALANCE ONLY TRAIN DATA
# ==========================
# ==========================
# BALANCE ONLY TRAIN DATA (TEMPORAL SEQUENCES)
# ==========================
def balance_train_only():

    print("\n=== BALANCING ONLY TRAIN DATA (TEMPORAL) ===")

    train_dir = os.path.join(SPLIT_DIR, "train")

    data = {}
    for c in CLASSES:
        class_dir = os.path.join(train_dir, c)
        data[c] = [os.path.join(class_dir, d) for d in os.listdir(class_dir)]

    max_count = max(len(v) for v in data.values())

    for cls, files in data.items():
        if len(files) < max_count:
            needed = max_count - len(files)
            print(f"Oversampling {cls} by {needed}")

            for i in range(needed):
                src = random.choice(files)
                new_dir = os.path.join(train_dir, cls, f"oversample_{uuid.uuid4().hex}")
                shutil.copytree(src, new_dir)

    for cls in CLASSES:
        print(cls, ":", len(os.listdir(os.path.join(train_dir, cls))))
# ==========================
# DATA GENERATOR
# ==========================
class TemporalGenerator(Sequence):

    def __init__(self,base_dir,split,augment=False):
        self.samples=[]
        self.augment=augment

        self.datagen=ImageDataGenerator(
            rotation_range=15,
            zoom_range=0.1,
            horizontal_flip=True
        )

        for label,cls in enumerate(CLASSES):
            p=os.path.join(base_dir,split,cls)
            for seq in os.listdir(p):
                self.samples.append((os.path.join(p,seq),label))

        random.shuffle(self.samples)

    def __len__(self):
        # 🔥 LIMIT STEPS PER EPOCH
        return min(MAX_STEPS, max(1, len(self.samples)//BATCH_SIZE))

    def __getitem__(self,idx):
        start = idx * BATCH_SIZE
        batch = self.samples[start:start + BATCH_SIZE]

        X=np.zeros((BATCH_SIZE,SEQ_LEN,224,224,3),dtype=np.float32)
        y=np.zeros((BATCH_SIZE,),dtype=np.int32)

        for i,(seq_path,label) in enumerate(batch):
            imgs=sorted(glob.glob(os.path.join(seq_path,"*.png")))
            for j in range(SEQ_LEN):
                img=Image.open(imgs[j]).convert("RGB").resize(IMG_SIZE)
                arr=np.array(img)
                if self.augment:
                    arr=self.datagen.random_transform(arr)
                X[i,j]=arr/255.0
            y[i]=label

        return X,y

# ==========================
# MODEL
# ==========================
def build_model():

    base=DenseNet121(weights="imagenet",include_top=False)

    # Fine-tune last 50 layers
    for layer in base.layers[:-50]:
        layer.trainable=False
    for layer in base.layers[-50:]:
        layer.trainable=True

    inp=layers.Input((SEQ_LEN,224,224,3))
    x=layers.TimeDistributed(base)(inp)
    x=layers.TimeDistributed(layers.GlobalAveragePooling2D())(x)
    x=layers.Bidirectional(layers.LSTM(128))(x)
    x = layers.Dense(64, activation="relu",
                 kernel_regularizer=keras.regularizers.l2(0.001))(x)
    x=layers.Dropout(0.5)(x)
    out = layers.Dense(
    1,
    activation="sigmoid",
    bias_initializer=keras.initializers.Constant(-1.0)
)(x)

    model=Model(inp,out)

    model.compile(
        optimizer=keras.optimizers.Adam(1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model
# ==========================
# GRADCAM + BOUND BOX
# ==========================
def gradcam_bbox(model,seq):

    base_model=model.layers[1].layer
    img_single=seq[:,0]

    grad_model=Model(
        base_model.input,
        [base_model.get_layer("conv5_block16_concat").output, base_model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs,preds=grad_model(img_single)
        loss=preds[:,0]

    grads=tape.gradient(loss,conv_outputs)
    pooled_grads=tf.reduce_mean(grads,axis=(0,1,2))
    conv_outputs=conv_outputs[0]

    heatmap=tf.reduce_sum(pooled_grads*conv_outputs,axis=-1)
    heatmap=tf.maximum(heatmap,0)/(tf.reduce_max(heatmap)+1e-8)
    heatmap=heatmap.numpy()

    heatmap=cv2.resize(heatmap,IMG_SIZE)
    heatmap_uint8=np.uint8(255*heatmap)
    heatmap_color=cv2.applyColorMap(heatmap_uint8,cv2.COLORMAP_JET)

    original=np.uint8(img_single[0]*255)
    overlay=cv2.addWeighted(original,0.6,heatmap_color,0.4,0)

    thresh=0.5*np.max(heatmap)
    contours,_=cv2.findContours((heatmap>thresh).astype(np.uint8),
                                cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        x,y,w,h=cv2.boundingRect(cnt)
        cv2.rectangle(overlay,(x,y),(x+w,y+h),(0,255,0),2)

    return overlay

# ==========================
# TRAIN MODEL
# ==========================
def train_model():

    train=TemporalGenerator(SPLIT_DIR,"train",augment=True)
    val=TemporalGenerator(SPLIT_DIR,"val")
    test=TemporalGenerator(SPLIT_DIR,"test")
   
        # ===== CLASS WEIGHT =====
    from sklearn.utils.class_weight import compute_class_weight

    labels = [label for _, label in train.samples]

    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(labels),
        y=labels
    )

    class_weights_dict = {i: class_weights[i] for i in range(len(class_weights))}

    print("Class Weights:", class_weights_dict)
   
   
   
   
   
        # ===== CHECK DATA LEAKAGE =====
    print("Unique train images:", len(set(train.samples)))
    print("Unique test images:", len(set(test.samples)))
    # ===== CHECK OVERLAP =====
    train_set = set([s[0] for s in train.samples])
    test_set  = set([s[0] for s in test.samples])
    overlap = train_set.intersection(test_set)
    print("Train-Test Overlap:", len(overlap))

    model=build_model()

    callbacks=[
        ReduceLROnPlateau(monitor='val_loss',factor=0.3,patience=5,min_lr=1e-6)
    ]

    history = model.fit(
        train,
        validation_data=val,
        epochs=EPOCHS,
        steps_per_epoch=MAX_STEPS,
        validation_steps=len(val),
        callbacks=callbacks,
        class_weight=class_weights_dict,
        verbose=1
    )

    model.save(MODEL_PATH)

    plt.figure()
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title("Accuracy")
    plt.legend(["Train","Val"])
    plt.show()

    plt.figure()
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title("Loss")
    plt.legend(["Train","Val"])
    plt.show()

    y_true, y_pred = [], []
    for i in range(len(test)):
        X, y = test[i]

        probs = model.predict(X).ravel()
        preds = (probs > 0.4).astype(int)

        print("Batch TB probability:", np.mean(probs))

        y_true.extend(y)
        y_pred.extend(preds)
       

    cm=confusion_matrix(y_true,y_pred)

    plt.figure()
    sns.heatmap(cm,annot=True,fmt="d",
                xticklabels=CLASSES,
                yticklabels=CLASSES)
    plt.title("Confusion Matrix")
    plt.show()

    print(classification_report(y_true,y_pred,target_names=CLASSES))

    return model
# ==========================
# CRMD - Clinical Risk-Aware Multi-Factor Decision
# ==========================
def compute_symptom_risk(symptoms_selected):

    risk_map = {
        "cough": 0.15,
        "fever": 0.10,
        "weight_loss": 0.15,
        "night_sweats": 0.15,
        "blood_sputum": 0.20
    }

    score = 0.0
    for s in symptoms_selected:
        score += risk_map.get(s, 0)

    return min(score, 1.0)


def crmd_fusion(image_prob, symptom_score):
    """
    Clinical Risk-Aware Multi-Factor Decision
    """
    final_score = (0.7 * image_prob) + (0.3 * symptom_score)
    return final_score
class GUI:

    def __init__(self, model):

        self.model = model

        self.root = tk.Tk()
        self.root.title("AI Tuberculosis Detection System - CRMD Enabled")
        self.root.state('zoomed')
        self.root.configure(bg="white")

        title = tk.Label(
            self.root,
            text="AI Tuberculosis Detection System (CRMD)",
            font=("Segoe UI", 24, "bold"),
            bg="white"
        )
        title.pack(pady=15)

        self.img_label = tk.Label(self.root, bg="white")
        self.img_label.pack(pady=10)

        self.result = tk.Label(
            self.root,
            font=("Segoe UI", 18, "bold"),
            bg="white"
        )
        self.result.pack(pady=5)

        self.symptoms_display = tk.Label(
            self.root,
            font=("Segoe UI", 14),
            bg="white",
            justify="center"
        )
        self.symptoms_display.pack(pady=10)

        # ===== Symptoms =====
        self.symptom_vars = {}

        symptom_frame = tk.LabelFrame(
            self.root,
            text="Select Symptoms",
            font=("Segoe UI", 12, "bold"),
            bg="white"
        )
        symptom_frame.pack(pady=10)

        symptoms_list = [
            ("Persistent Cough", "cough"),
            ("Fever", "fever"),
            ("Weight Loss", "weight_loss"),
            ("Night Sweats", "night_sweats"),
            ("Blood Sputum", "blood_sputum")
        ]

        for i, (label, key) in enumerate(symptoms_list):
            var = tk.IntVar()
            chk = tk.Checkbutton(
                symptom_frame,
                text=label,
                variable=var,
                font=("Segoe UI", 11),
                bg="white"
            )
            chk.grid(row=i//2, column=i%2, padx=20, pady=5, sticky="w")
            self.symptom_vars[key] = var

        # ===== Buttons =====
        btn_frame = tk.Frame(self.root, bg="white")
        btn_frame.pack(pady=20)

        btn_style = {
            "font": ("Segoe UI", 12),
            "width": 15,
            "bg": "#1976D2",
            "fg": "white",
            "bd": 0,
            "cursor": "hand2"
        }

        tk.Button(btn_frame, text="Select Image",
                  command=self.open_image, **btn_style).grid(row=0, column=0, padx=15)

        tk.Button(btn_frame, text="Open Camera",
                  command=self.open_camera, **btn_style).grid(row=0, column=1, padx=15)

        tk.Button(btn_frame, text="Open Video",
                  command=self.open_video, **btn_style).grid(row=0, column=2, padx=15)

    # =====================
    # CRMD PREDICTION
    # =====================
    def predict_and_display(self, seq, frame=None):

        image_prob = float(self.model.predict(seq, verbose=0)[0][0])

        selected = [k for k,v in self.symptom_vars.items() if v.get()==1]
        symptom_score = compute_symptom_risk(selected)

        final_prob = crmd_fusion(image_prob, symptom_score)

        if final_prob <= 0.5:
            stage = "Normal"; color = "green"
        elif final_prob <= 0.7:
            stage = "Early"; color = "red"
        elif final_prob <= 0.85:
            stage = "Moderate"; color = "red"
        else:
            stage = "Severe"; color = "red"

        self.result.config(
            text=f"{stage} | Image: {image_prob:.2f} | Clinical Risk: {symptom_score:.2f} | Final: {final_prob:.2f}",
            fg=color
        )

        self.symptoms_display.config(text=STAGE_INFO[stage])

        overlay = gradcam_bbox(self.model, seq)
        overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

        img = ImageTk.PhotoImage(Image.fromarray(overlay).resize((350, 350)))
        self.img_label.config(image=img)
        self.img_label.image = img

        if frame is not None:
            overlay_cv = cv2.resize(overlay, (frame.shape[1], frame.shape[0]))
            cv2.imshow("TB Detection - CRMD Enabled", overlay_cv)

    # =====================
    # IMAGE
    # =====================
    def open_image(self):

        f = filedialog.askopenfilename()
        if not f:
            return

        img = Image.open(f).convert("RGB").resize(IMG_SIZE)
        arr = np.array(img)/255.0

        seq = np.repeat(arr[np.newaxis,...], SEQ_LEN, axis=0)
        seq = np.expand_dims(seq,0)

        self.predict_and_display(seq)

    # =====================
    # CAMERA
    # =====================
    def open_camera(self):

        cap = cv2.VideoCapture(0)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = cv2.resize(rgb, IMG_SIZE)
            arr = np.array(img)/255.0

            seq = np.repeat(arr[np.newaxis,...], SEQ_LEN, axis=0)
            seq = np.expand_dims(seq,0)

            self.predict_and_display(seq, frame)

            if cv2.waitKey(1) == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

    # =====================
    # VIDEO
    # =====================
    def open_video(self):

        f = filedialog.askopenfilename()
        if not f:
            return

        cap = cv2.VideoCapture(f)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = cv2.resize(rgb, IMG_SIZE)
            arr = np.array(img)/255.0

            seq = np.repeat(arr[np.newaxis,...], SEQ_LEN, axis=0)
            seq = np.expand_dims(seq,0)

            self.predict_and_display(seq, frame)

            if cv2.waitKey(1) == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

    def start(self):
        self.root.mainloop()
if __name__=="__main__":

    merge_datasets()
    split_dataset()
    balance_train_only()

    model = train_model()

    print("Training Completed Successfully!")

    gui = GUI(model)
    gui.start()
