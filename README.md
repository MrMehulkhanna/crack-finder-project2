# Crack Finder: Road Inspection App (Project 2)

**UCS668 Edge AI and Robotics: Data Centre Vision** · Thapar Institute of Engineering and Technology
Mehul Khanna (102323034) · Submitted to Dr. Shikha

Give it a road photo and it produces an inspection report:
1. colours every crack pixel red (**segmentation**, tiny U-Net),
2. counts the separate cracks,
3. draws a box around each crack (**detection** idea),
4. gives a **damage level** (Low / Medium / High) with repair advice.

| | |
|---|---|
| Data | 332 road photos with crack masks (CRACK500 + DeepCrack), 266 train / 66 test |
| Model | U-Net with skip connections, 117,681 weights (0.5 MB) |
| Loss | BCE + Dice (cracks are only ~3.5% of pixels) |
| Result | **IoU 0.654**, Dice 0.790 on unseen photos |

## Run
```bash
pip install -r requirements.txt
streamlit run app_project2.py
```

## Files
```
seg_lab.py            dataset, U-Net, BCE+Dice loss, IoU, training
app_project2.py       Streamlit app (summary, inspect a road, learn how it works)
data/                 images/ and masks/ (256x256)
results/              tiny_unet.pt, seg_results.json
report/report_project2.pdf
```

Data: CRACK500 and DeepCrack via [Hugging Face](https://huggingface.co/datasets/xcll/crack500_and_deepcrack).
Course material: Dr. Jhilik Bhattacharya, [UCS668](https://sites.google.com/thapar.edu/jhilikbhattacharya/).
