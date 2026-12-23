const GUIDE_ITEMS = [
  {
    title: "What is 4-View TTA?",
    body: "Test-Time Augmentation (TTA) evaluates four variations of the same image before deciding: the full frame, two slightly tighter center crops, and a gently brightened copy. Averaging those four outputs reduces sensitivity to minor camera shifts or dim cabin lighting. Horizontal mirroring is never used so left-hand and right-hand phone or texting classes stay accurate.",
  },
  {
    title: "Why use four AI models together?",
    body: "Each architecture captures different visual cues: ConvNeXt-Base CLIP and ConvNeXt-Small specialize in fine local details like fingers, phones, and cups; EVA-02 Small is a vision transformer that compares relationships across the entire scene; and CAFormer-S36 combines both approaches. Combining their calibrated weighted votes produces steadier predictions on new drivers than relying on one model.",
  },
  {
    title: "Why use a single model for live webcam?",
    body: "Live video sends continuous frames back-to-back, and running four models per frame takes roughly four times longer than running one. Fast Single mode uses only ConvNeXt-Base CLIP for quicker feedback and lower GPU load. You can switch between 4-Model Ensemble and Fast Single at any time.",
  },
  {
    title: "What is an attention heatmap (Grad-CAM++)?",
    body: "Behind the scenes, our backend supports Grad-CAM++ attention heatmaps for engineering inspection. A heatmap highlights the exact regions of a frame—such as a phone in hand, a drink, or a turned head—that most influenced the predicted class, helping verify the model focuses on driver behavior rather than the background.",
  },
];

export function HowItWorks() {
  return (
    <section id="how-it-works" className="band">
      <div className="container">
        <div className="band-header">
          <div>
            <h2 className="band-title">How It Works</h2>
            <p className="band-lead">
              A plain-English overview of the models and techniques behind the tool.
            </p>
          </div>
        </div>

        <div className="guide-grid">
          {GUIDE_ITEMS.map((item) => (
            <div key={item.title} className="guide-item">
              <h3 className="guide-title">{item.title}</h3>
              <p className="guide-body">{item.body}</p>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
