# Latent visualization with VQGAN and Gemma

This project was developed for the Generative Models for Images course in the Postgraduate Program in Computer Science at the Federal University of Minas Gerais (UFMG).

**Authors:** Clarissa Loures, Danil Pimentel, Gabriel Veloso, Kamil Nuriev, and Luan Borges.

The goal of this project is to inspect text-vision alignment in intermediate representations of Gemma 3. The project is based on [Representations of Text and Images Align From Layer One](https://arxiv.org/abs/2601.08017), and it adapts their method by replacing the Deep Dream image generation backend by optimizing a VQGAN image latent instead. 

The motivation is to see if the VQGAN pretrained image prior would be able to recover patterns like color and texture which are not well retrieved by the DeepDream approach.

## How it works

1. **Extract textual direction.** We input the text into gemma-3-4b-it, and capture the output of a selected layer, averaging the textual hidden states, and recentering by the mean of previously computed activations.

2. **Generate an image.** We load the pretrained valhalla/vqgan_imagenet_f16_16384 VQGAN. An initial codebook latent image is created and afterwards decoded into an image passed to the model.

3. **Measure alignment.** Based on the original paper and additional VQGAN-Clip image generation material, we create random shifted and noisy versions of the original image and pass them through Gemma. The captured activations are then compared against the desired text ones, a softmax combines patch similarity with a spatial prior, and the weighted representation is optimized for cosine similarity by default.

4. **Update and save.** AdamW updates the latent with a cosine learning-rate schedule. The objective combines representation alignment with VQGAN latent commitment as well as distance from original image.

## Example generations

The images below show examples of VQGAN–Gemma generations.

| Fear | Astronaut | Chaos |
| --- | --- | --- |
| ![Fear generation](assets/alignment-alien.png) | ![Astronaut generation](assets/alignment-astronaut.jpeg) | ![Chaos generation](assets/alignment-battle.jpeg) |

| Castle | Beauty | Giraffe |
| --- | --- | --- |
| ![Castle generation](assets/alignment-castle.jpeg) | ![Beauty generation](assets/alignment-flowers.jpeg) | ![Giraffe generation](assets/alignment-giraffe2.png) |

| Happiness | Liberty | Volcano |
| --- | --- | --- |
| ![Happiness generation](assets/alignment-smiley.png) | ![Liberty generation](assets/alignment-statue.png) | ![Volcano generation](assets/alignment-volcano.jpeg) |

## Installation 

The current code allocates the VQGAN and Gemma on separate GPUs, so at least two GPUs are needed in order to execute the current code.

```bash
git clone https://github.com/CompVis/taming-transformers.git src/taming-transformers
uv sync

uv run python vqgan_gemma.py --target giraffe --layer 5 --out results/giraffe/layer-5
```

## Evaluation

The separate evaluation pipeline uses **Claude Sonnet 4.5** for image recognition and **Claude Haiku 4.5** for judging, through Amazon Bedrock. Deployment requires AWS credentials and permissions, CDK bootstrapping, and access to the configured Bedrock models. Bedrock calls and AWS resources incur costs. See [`evaluation/README.md`](evaluation/README.md) for setup, deployment, verification, and model details.

1. **Upload images.** Place images under `data/layer_<layer>/<category>/<label>/<variant>.<ext>` in the pipeline’s S3 bucket. S3 event triggers recognition. For each image, the model receives two prompts, the first is a **stringent** open-ended question ("What is in the image? One word.") and the second is a **lenient** question that gives the category and asks the model to guess.

2. **Judge each response.** Each recognition response triggers a text-only judging call. The judge receives the original request, the recognition response, and the target concept, then returns a binary response. 

3. **Aggregate and plot results.** The report script groups successful judgments by category, concept, layer, and prompt type. It calculates the recognition rate as the number of `1` judgments divided by the number of stored judgments, and reports Wilson and Wald 95% confidence intervals. 


```bash
# Preview the upload using the actual CDK-created bucket name and generation output root.
evaluation/.venv/bin/python evaluation/scripts/upload_experiment_results.py \
  --source word_experiment_vqgan_gemma --bucket <bucket-name> --profile <profile> --dry-run

# Upload the images and start evaluation.
evaluation/.venv/bin/python evaluation/scripts/upload_experiment_results.py \
  --source word_experiment_vqgan_gemma --bucket <bucket-name> --profile <profile>

evaluation/.venv/bin/python evaluation/scripts/generate_recognition_report.py --profile <profile>
evaluation/.venv/bin/python evaluation/scripts/plot_recognition_rate.py \
  --csv evaluation/reports/recognition_rate_by_layer_lenient.csv \
  --output evaluation/reports/recognition_rate_by_layer_lenient.png --ci wilson
```
