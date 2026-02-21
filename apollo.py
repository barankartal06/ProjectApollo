print("bla")
import os
from demucs.separate import main as demucs_main
import librosa
import numpy as np
import torch
import shutil

#DIRECTORY DECLARATİON
TEMP_DIR = None
RAW_DIR = input('Add your raw file path here: ').strip().strip('"').strip("'")
STEM_OUT_DIR = None

if os.path.exists("config.txt"):
    with open("config.txt", "r") as f:
        for line in f:
            if "=" in line:
                key, value = line.strip().split("=", 1)
                value = value.strip().strip('"').strip("'")  # remove spaces and quotes
                if value == "None":  # interpret "None" as Python None
                    value = None
                if key.strip() == "TEMP_DIR":
                    TEMP_DIR = value
                elif key.strip() == "STEM_OUT_DIR":
                    STEM_OUT_DIR = value

print("TempDir is set to: " + TEMP_DIR)
print("OutDir is set to: " + STEM_OUT_DIR)

#CUDA/CPU DETECTION
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print(device.capitalize() + " will be used to run stem seperation.")


def detect_bpm(y, sr):
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    return tempo

def detect_bpm_from_drums(RAW_DIR):
     # Create temp folder for drum extraction
    drums_dir = os.path.join(TEMP_DIR, "drums_extract")
    os.makedirs(drums_dir, exist_ok=True)

    demucs_args_onlydrum = [
        "-n", "htdemucs",
        "-d", device,
        "--two-stems","drums",
        "--out", drums_dir,
        RAW_DIR
    ]

    #RUN DEMUCS ON SPECIFIED PARAMETERS ABOVE
    demucs_main(demucs_args_onlydrum)

    # Get path to extracted drums file
    drums_file = None
    for root, dirs, files in os.walk(drums_dir):
        for file in files:
            if file.endswith(".wav"):
                drums_file = os.path.join(root, file)
                break

    if not drums_file:
        raise FileNotFoundError("No drums file found after Demucs separation.")

    # Load extracted drums
    y, sr = librosa.load(drums_file, mono=True)

    # Detect BPM
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    print(f"Detected BPM (from drums): {float(tempo):.2f}")

    # Delete extracted drums directory
    shutil.rmtree(drums_dir, ignore_errors=True)

    return tempo

def detect_key_mode(y, sr):
    y_harmonic = librosa.effects.harmonic(y)
    chroma = librosa.feature.chroma_cqt(y=y_harmonic, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)

    major_template = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
                               2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    minor_template = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
                               2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

    major_template /= major_template.sum()
    minor_template /= minor_template.sum()

    def correlate_template(chroma_vec, template):
        corrs = []
        for i in range(12):
            rolled = np.roll(template, i)
            corr = np.corrcoef(chroma_vec, rolled)[0,1]
            corrs.append(corr)
        return corrs

    major_corrs = correlate_template(chroma_mean, major_template)
    minor_corrs = correlate_template(chroma_mean, minor_template)

    max_major = max(major_corrs)
    max_minor = max(minor_corrs)

    if max_major >= max_minor:
        mode = 'major'
        key_index = major_corrs.index(max_major)
    else:
        mode = 'minor'
        key_index = minor_corrs.index(max_minor)

    note_names = ['C', 'C#', 'D', 'D#', 'E', 'F',
                  'F#', 'G', 'G#', 'A', 'A#', 'B']
    key = note_names[key_index]

    return key, mode


def analyze_audio(RAW_DIR):
    # Load audio
    y, sr = librosa.load(RAW_DIR , mono=True)

    # Detect BPM and key/mode
    if TEMP_DIR == None:
        bpm = detect_bpm(y , sr)  
    else: 
        bpm =detect_bpm_from_drums(RAW_DIR)   
    key, mode = detect_key_mode(y, sr)

    bpm = float(np.array(bpm).flatten()[0])
    print(f"BPM: {bpm:.2f}, Key: {key}, Mode: {mode}")

def main_stem_seperate():
    
    modelInt= int(input('Please choose model: 1=quad, 2=quad-quality, 3=hexa -> '))
    modelName = ''
    modelAction = ""

    if modelInt == 1:
        modelName = 'htdemucs'
        modelAction = "4 stems seperated!"
    elif modelInt == 2:
        modelName='htdemucs_ft'
        modelAction = "4 stems seperated with boosted quality!"
    elif modelInt == 3:
        modelName = 'htdemucs_6s'
        modelAction = "6 stems seperated!" 
    else:
        print('Please enter a number between 1-3.')

    demucs_args = [
        '-n', modelName,
        '-d', device,
        RAW_DIR
    ]

    if STEM_OUT_DIR is not None:
        demucs_args.extend(["--out", STEM_OUT_DIR,])

    formatInt= int(input('Please choose format: 1=flac, 2=wave, 3=mp3 -> '))
    if formatInt == 1:
        demucs_args.append('--flac')
    elif formatInt == 2:
        pass
    elif modelInt == 3:
        demucs_args.append('--mp3') 
    else:
        print('Invalıd input. Defaulting to WAV.')

    demucs_main(demucs_args)
    print(modelAction)

    

def quad_stem_seperate():
    
    demucs_args_quad = [
        "-n", "htdemucs",
        "-d", device,
        "--flac",
        "--out", STEM_OUT_DIR,
        RAW_DIR
    ]

    demucs_main(demucs_args_quad)
    print("4 stems seperated!")

def quad_stem_seperate_quality():
    
    demucs_args_quad = [
        "-n", "htdemucs_ft",
        "-d", device,
        "--flac",
        "--out", STEM_OUT_DIR,
        RAW_DIR
    ]

    demucs_main(demucs_args_quad)
    print("4 stems seperated! (with boosted quality)")

def hexa_stem_seperate():
    
    demucs_args_hexa = [
        "-n", "htdemucs_6s",
        "-d", device,
        "--flac",
        "--out", STEM_OUT_DIR,
        RAW_DIR
    ]

    demucs_main(demucs_args_hexa)
    print("6 stems seperated!")


choice=int(input("Which operation do you want to perform: 1= Key & BPM, 2= Stem Seperation, 3= Both ->  "))
if choice== 1:
    analyze_audio(RAW_DIR)
elif choice == 2:
    main_stem_seperate()
elif choice == 3:
    analyze_audio(RAW_DIR)
    main_stem_seperate()
else:
    print("Invalid input. Please try again.")
    