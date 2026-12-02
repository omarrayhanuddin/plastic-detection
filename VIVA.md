# PlasticVision — Viva Notes

## A short answer you can say out loud

> PlasticVision is a website that helps identify plastic litter in photos. I can
> upload a picture, and it draws a box around each item it detects and tells me
> what type of plastic waste it looks like. We started with a small, already
> trained model called YOLOv8 Nano and trained it further using labeled photos
> from PlasticVision-BD. We connected the model to a Django website so users
> can upload photos and revisit their results. The model saved in our app is
> from epoch 17. It scored 83.9% mAP@0.50 on the validation set, which measures
> how well it finds, labels, and places boxes around objects.

## What problem did we try to solve?

Checking photos of litter by hand takes time, especially when a photo contains
several objects. Our app helps by showing **what it found and where it found
it**. For example, it can mark a bottle on the left and a packet on the right
in the same image. This is a university prototype for helping with visual
inspection. It supports still images and detects five types of plastic waste.

## What data did we use?

We used [PlasticVision-BD, version 2](https://doi.org/10.17632/wsxmhf8sgv.2)
from Mendeley Data. The photos came with labels. Each label gives the class
(type of object) and the position and size of its box.

The project brief lists **6,356 source images** and **7,918 boxes**. The
prepared ZIP we actually used was a Roboflow export containing **15,104 image
files** and **18,862 labeled boxes**. It includes modified copies of training
images, such as slightly rotated versions. The two image counts refer to the
source dataset and the prepared export, respectively.

| Split | Images | What we used it for |
| --- | ---: | --- |
| Training | 13,206 | The model learned from these photos and their labels. |
| Validation | 1,269 | We measured performance during training and chose the best saved model. |
| Test | 629 | This separate split was held out from training. We used a sample from it for the live demo. |

The five classes are **Plastic-Bottle**, **Plastic-Cup**, **Plastic-Packet**,
**Plastic-Straw**, and **Polythene** (such as thin plastic bags or film).

## How did we build it?

1. **Prepare the data.** We downloaded the labeled dataset, kept its existing
   splits, and configured the training script to find the images and know what
   each class number means.
2. **Fine-tune the model.** YOLOv8 Nano already knew general visual patterns
   from training on a public dataset called COCO. We trained it further on our
   five plastic classes using PyTorch and Ultralytics. Training used the RTX
   2060 GPU and a 640 × 640 input size. One **epoch** means one pass through
   the training set.
3. **Save the best model.** We stopped after **18 completed epochs**. The
   **epoch 17** checkpoint gave the best validation result by mAP@0.50:0.95.
   A **checkpoint** is a file containing the model's saved state. Our website
   uses [`detector/weights/best.pt`](detector/weights/best.pt).
4. **Connect it to a website.** Django checks the uploaded JPG or PNG and
   sends it to the trained model. The model returns the object types, their
   box positions, and confidence scores. The app displays the marked image
   and a result table, then saves the result in SQLite so it appears in History.
   Running the trained model on a new photo is called **inference**. An upload
   runs inference and does not train the model again.

## How well does the current model work?

These scores are for **epoch 17 on the validation set**, from
[`training/runs/plastic_v1/results.csv`](training/runs/plastic_v1/results.csv).
We have not reported scores for the entire test split. **mAP** stands for
*mean average precision*. It combines how well the detector does across the
five classes while considering predictions at different confidence levels.

| Measure | Result | Plain-English meaning |
| --- | ---: | --- |
| mAP@0.50 | **83.9%** | Combines scores across the five classes. A match requires the correct class and enough overlap between the predicted box and the labeled box. |
| mAP@0.50:0.95 | **57.7%** | A stricter score that also checks how closely the predicted boxes fit. |
| Precision | **86.1%** | How often the detections the model made were correct in the evaluation. |
| Recall | **77.6%** | How often the model found objects that were actually labeled in the evaluation. |

If asked **“What is your accuracy?”**, say: **“Our validation score was 83.9%
mAP@0.50. We use mAP because the model has to find each object and place a box
around it, as well as give it the right label.”** The score is not the percent
of photos that were completely correct.

If asked what **0.50** means: the area where the two boxes overlap must be at
least half the total area they cover together. This is called **Intersection
over Union (IoU)**. For mAP@0.50:0.95, the overlap requirement is raised in steps
up to 95%, so a loosely drawn box is less likely to count.

## Common viva questions

- **Why YOLOv8 Nano?** It's a small, fast object detection model that can find
  several objects in one picture. The smaller model makes a live demo practical.
- **Why start with a pretrained model?** It already understands basic visual
  patterns like edges and shapes. We can focus the extra training on plastic
  waste instead of teaching it everything from scratch. This is called
  *transfer learning*.
- **How is detection different from image classification?** Classification
  gives a label to a whole image. Detection can give several labels and show
  where each object is by drawing a box around it.
- **What does a confidence score mean?** It's how sure the model is about one
  prediction. The app shows detections at or above **0.40** confidence by
  default. Lowering it may show more real objects, but it can also show more
  wrong guesses. Confidence on one box is different from mAP for the model.
- **Why split the data?** The model learns on the training photos. Validation
  lets us compare saved models on photos they did not learn from. A separate
  test set gives us another way to check the chosen model on unseen examples.
- **Why use epoch 17 if we completed 18?** Epoch 17 scored better on the
  validation set. An extra pass through the training data does not always
  improve how the model works on other photos.
- **What did we build ourselves?** We set up the data and training process,
  fine-tuned the model for five plastic classes, and built the upload, result,
  and history pages. We used YOLOv8 and the existing PlasticVision-BD dataset.
- **Where can it get things wrong?** Small straws, blurry photos, partly
  hidden objects, and unfamiliar backgrounds can cause mistakes. It only
  predicts the five classes it was trained for. A low score or an empty result
  does not prove the image has no plastic.
- **How could it be improved?** Add more examples of small and partly hidden
  items, especially from different locations, then evaluate the selected model
  on the entire test split and report scores for each class.

## Show it in the viva

1. Open the [upload page](http://127.0.0.1:8000/), choose a photo, and click
   **Detect Plastic Waste**.
2. On the result page, point to one box, its class, and its confidence score.
   The [saved demo](http://127.0.0.1:8000/result/1/) shows a plastic packet and
   a bottle from one held-out photo.
3. Open [History](http://127.0.0.1:8000/history/) to show that earlier results
   are saved.

If the website is closed, run `.venv\Scripts\python.exe manage.py runserver`
from the `plastic_detector` folder. The trained weights are already saved, so
you can run the demo without retraining.
