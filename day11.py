import mne
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load
sample_folder = mne.datasets.sample.data_path()
raw_file = sample_folder / "MEG" / "sample" / "sample_audvis_raw.fif"
raw = mne.io.read_raw_fif(raw_file, preload=True)
raw.pick_types(meg=False, eeg=True)
raw.filter(1, 40)

# 1. Get events (the moments sounds/sights happened) + their labels
raw = mne.io.read_raw_fif(raw_file, preload=True)

# 1. Get events FIRST — while STI 014 still exists
events = mne.find_events(raw, stim_channel='STI 014')

# Event IDs: we only want auditory (1,2) vs visual (3,4)
event_id = {'auditory/left': 1, 'auditory/right': 2,
            'visual/left': 3, 'visual/right': 4}

# 2. Epochs = cut data around each event, auto-labeled
epochs = mne.Epochs(raw, events, event_id, tmin=0, tmax=0.5,
                    baseline=None, preload=True)

# 3. Make features: band power per epoch
psds, freqs = epochs.compute_psd(fmin=1, fmax=40).get_data(return_freqs=True)
# psds shape: (n_epochs, n_channels, n_freqs)

# average across channels and freqs → simple features
X = psds.mean(axis=2)   # features: one row per epoch
print("Features shape:", X.shape)

# 4. Labels: auditory (1,2) = 0, visual (3,4) = 1
y = epochs.events[:, 2]
y = np.where(y <= 2, 0, 1)   # 0 = sound, 1 = sight
print("Labels shape:", y.shape)

# 5. Split into training + testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 6. Train the classifier
model = RandomForestClassifier()
model.fit(X_train, y_train)

# 7. Test on UNSEEN data
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print("Accuracy on unseen data:", accuracy)