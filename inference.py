
import json, numpy as np, cv2, torch
from PIL import Image
from safetensors.torch import load_file
from torchvision import transforms as T
from lungnet import LungNet

def load(path="."):
    cfg = json.load(open(f"{path}/config.json"))
    m = LungNet(cfg["n_types"], cfg["n_stages"]); m.load_state_dict(load_file(f"{path}/model.safetensors")); m.eval()
    return m, cfg

def predict(image_path, path="."):
    m, cfg = load(path)
    g = np.asarray(Image.open(image_path).convert("L"))
    if cfg["use_clahe"]: g = cv2.createCLAHE(2.0, (8, 8)).apply(g)
    x = T.Compose([T.Resize((cfg["img_size"],)*2), T.ToTensor(), T.Normalize(cfg["mean"], cfg["std"])])(Image.fromarray(g).convert("RGB"))[None]
    with torch.no_grad():
        lt, ls = m(x)
    pt, ps = lt.softmax(1)[0], ls.softmax(1)[0]
    return {"type": dict(zip(cfg["types"], pt.tolist())), "stage": dict(zip(cfg["stages"], ps.tolist()))}

if __name__ == "__main__":
    import sys; print(predict(sys.argv[1]))
