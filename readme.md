# EEGEmotions-27 Dataset

**EEGEmotions-27** is a dataset of raw EEG recordings collected during affective elicitation experiments. It contains data from 88 participants as they experienced 27 distinct emotional states while watching emotionally evocative video clips.

-----

## 📁 Dataset Structure

### EEG Raw Data

  - **Location**: `eeg_raw/`
  - **File Format**: `{Participant_ID}_{Emotion_ID}.0.txt`
      - Example: `12_5.0.txt` → Participant 12, Emotion 5 (Anger)
  - **Data Format**: Plain text EEG time series (14 channels from Emotiv X headset, sampled at 256Hz)

### Emotion ID Mapping

| Emotion ID | Emotion         |
|------------|-----------------|
| 1          | admiration      |
| 2          | adoration       |
| 3          | aesthetic       |
| 4          | amusement       |
| 5          | anger           |
| 6          | anxiety         |
| 7          | awes            |
| 8          | awkwardness     |
| 9          | boredom         |
| 10         | calmness        |
| 11         | confusion       |
| 12         | craving         |
| 13         | disgust         |
| 14         | empathic pain   |
| 15         | entrancement    |
| 16         | excitement      |
| 17         | fear            |
| 18         | horror          |
| 19         | interest        |
| 20         | joy             |
| 21         | nostalgia       |
| 22         | relief          |
| 23         | romance         |
| 24         | sadness         |
| 25         | satisfaction    |
| 26         | sexual desire   |
| 27         | surprised       |

⭐ **Note:** The publicly released dataset includes data from trials where the self report rating score was either 4 or 5. Data points with self report ratings of 1, 2, or 3 were filtered out and are not included in the public release.

-----

### 👤 Participant Information

  - **File**: `participants_info.csv`
  - **Fields**:
      - `Participant ID`
      - `Gender`:
          - `1` = Male
          - `2` = Female
      - `Age`:
          - `2` = 20s
          - `3` = 30s
          - `4` = 40s
          - `5` = 50s
          - `6` = 60s
      - `Nation`:
          - `1` = Korean
          - `2` = Vietnamese

-----

### 📌 Other Files

  - `emotivX_channels_location.ced`
    → Electrode position file for Emotiv X EEG headset (14 channels).

  - `video_clips/`
    → Contains video stimuli used for emotion elicitation.

-----

## 📜 Citation

If you use this dataset in your research, please cite the following papers:

**1. Survey Paper:**

Phuong, H.T., Im, E.T., Oh, M.S., & Gim, G.Y. (2025). EEG-Based Emotion Recognition: A Review and Emerging Paths. *IEEE Access*, *13*, 165037-165060.
DOI: https://doi.org/10.1109/ACCESS.2025.3610918

```bibtex
@ARTICLE{11168214,
  author={Huy-Tung, Phuong and Eun-Tack, Im and Myeong-Seok, Oh and Gwang-Yong, Gim},
  journal={IEEE Access}, 
  title={EEG-Based Emotion Recognition: A Review and Emerging Paths}, 
  year={2025},
  volume={13},
  number={},
  pages={165037-165060}
}
```

**2. Dataset Paper:**

Phuong, H.T., Im, E.T., Oh, M.S., & Gim, G.Y. (2025). EEGEmotions-27: A Large-Scale EEG Dataset Annotated With 27 Fine-Grained Emotion Labels. *IEEE Access*, *13*, 176915-176932.
DOI: https://doi.org/10.1109/ACCESS.2025.3620677

```bibtex
@ARTICLE{11202184,
  author={Huy-Tung, Phuong and Eun-Tack, Im and Myeong-Seok, Oh and Gwang-Yong, Gim},
  journal={IEEE Access}, 
  title={EEGEmotions-27: A Large-Scale EEG Dataset Annotated With 27 Fine-Grained Emotion Labels}, 
  year={2025},
  volume={13},
  number={},
  pages={176915-176932}
}
```

-----

## ⚠️ Privacy Risk Notice and No Re-identification

**Risk.** EEG carries person-specific patterns. The files contain no names, but removing names does not make EEG anonymous.

**Do not:**
  1. identify, or try to identify, any participant;
  2. link these data to a named or otherwise identifiable person, including through other EEG recordings, social media, or public or commercial records;
  3. contact, or try to contact, any participant;
  4. use these data, or models trained on them, to recognise, profile or monitor participants;
  5. publish or share anything that reveals, or helps others reveal, a participant's identity.

**Privacy and security research** that matches coded records only to other coded records, never to a name or a real person, is welcome. Please obtain ethics review where your institution requires it, and report results in aggregate.

**If you share or adapt the data,** please keep this notice with it.

**If you identify someone by accident,** stop, do not record or share the identity, and write to huytungst@gmail.com.

**Relation to the license.** These terms protect the participants' privacy. CC BY-NC 4.0 is a copyright license and does not license privacy rights (Section 2(b)(1)). Data protection law, including Korea's Personal Information Protection Act, may apply to your use. This notice does not change the copyright permissions below.

*Notice added: 7 December 2026*

-----

## ⚖️ License

This dataset is licensed under **[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)**
You are free to use, share, and adapt the data **for non-commercial purposes**, with proper attribution.

-----

## 📞 Contact

For questions or collaboration, please contact huytungst@gmail.com.
