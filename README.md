# Image Classifier (Live App)

**[Try the live app](https://veera-image-classifier.streamlit.app/)**

Upload a photo and a pretrained ResNet18 guesses what is in it, with its top guesses and confidence. If the model is not confident enough, the app says "Not sure" instead of announcing an answer.

## How it works
- Model: ResNet18 pretrained on ImageNet (1,000 categories, 11,689,512 weights), loaded from torchvision
- Preprocessing: resize, centre-crop to 224x224, normalise (the same steps the model was trained with)
- Softmax turns the model's 1,000 raw scores into probabilities, and the top guesses are shown
- Phone photos are rotated correctly using their EXIF orientation note

## What I tested (my own photos)
| Photo | Top guess | Result |
|---|---|---|
| Chair | rocking chair, 99.8% | Right kind of object |
| Cat | Egyptian cat 61.6% (tabby 24.9%, tiger cat 11.6%) | Correct, all three labels are cats |
| Dog | American Staffordshire terrier 65.2% (Staffordshire bullterrier 31.7%) | Correct |
| Water bottle | lipstick 45.3%, water bottle 3rd at 10.9% | Wrong top guess, right answer in the top 3 |
| Idli (not an ImageNet category) | mushroom 32.7% | Forced to pick something, with low confidence |

## What I learned
- The model has exactly 1,000 labels and cannot say "none of these". For an idli it named a mushroom.
- Confidence helped: all three wrong answers in my small test (45%, 33%, 12%) scored lower than every correct one (61% to 99.8%), so a 50% threshold flagged them. Six photos is a very small sample, and image models can still be confidently wrong, so this is a filter, not a guarantee.
- Similar labels split the probability (cat photo: 61.6% on the top label, but 98.1% across the three cat labels), so a low top score does not always mean confusion.
- Top-1 versus top-5: the correct label for my bottle photo was third.
- Transfer learning: ResNet18 has about 115 times more weights than my Day 5 digit network, and I did not train it.

## Safety limits
- JPG or PNG only, up to 5 MB, images are shrunk to at most 1024 pixels
- The page asks users not to upload private photos or photos of people

## Limitations
- Only 1,000 ImageNet labels: no food like idli, no general "person" category
- Confidence is not accuracy
- The threshold was chosen from a handful of photos, not a proper evaluation
- Runs on a free tier and may be slow to wake up

## Run locally
1. pip install -r requirements.txt
2. streamlit run app.py

## Tools
Python, PyTorch (CPU), torchvision (ResNet18), Pillow, Streamlit
