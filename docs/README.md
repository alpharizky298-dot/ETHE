# ETHE engineering documentation

- [v0.7 roadmap](ROADMAP_v0.7.md)
- [Hybrid development and training automation](HYBRID_AUTOMATION.md)
- [Colab v0.7 training notebook](../notebooks/ETHE_v0.7_Colab_Runner.ipynb)
- [Experiment record template](EXPERIMENT_TEMPLATE.md)
- [Dataset Builder guide](../data/DATASET_BUILDER.md)

The documentation distinguishes automated CI from GPU training. GitHub-hosted
CI runners validate code; they are not a persistent training GPU. Colab
training requires an authorized, user-started runtime unless a separately
managed GPU worker is provisioned.
