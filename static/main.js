const imageInput = document.getElementById("imageInput");
const predictBtn = document.getElementById("predictBtn");
const statusText = document.getElementById("status");
const predictedClassText = document.getElementById("predictedClass");
const probabilityList = document.getElementById("probabilityList");
const previewImage = document.getElementById("previewImage");

function setStatus(message, type = "") {
  statusText.textContent = message;
  statusText.className = "status";
  if (type) {
    statusText.classList.add(type);
  }
}

function clearResults() {
  predictedClassText.textContent = "Class: --";
  probabilityList.innerHTML = "";
}

imageInput.addEventListener("change", () => {
  clearResults();

  const file = imageInput.files && imageInput.files[0];
  if (!file) {
    previewImage.src = "";
    previewImage.classList.add("hidden");
    setStatus("No image uploaded yet.");
    return;
  }

  if (!file.type.startsWith("image/")) {
    previewImage.src = "";
    previewImage.classList.add("hidden");
    setStatus("Unsupported file. Please choose an image file.", "error");
    return;
  }

  const previewUrl = URL.createObjectURL(file);
  previewImage.src = previewUrl;
  previewImage.classList.remove("hidden");
  setStatus("Image selected. Click Predict.");
});

predictBtn.addEventListener("click", async () => {
  if (!imageInput.files || imageInput.files.length === 0) {
    setStatus("Please select an image first.", "error");
    return;
  }

  const file = imageInput.files[0];
  if (!file.type.startsWith("image/")) {
    setStatus("Unsupported file. Please choose an image file.", "error");
    return;
  }

  const formData = new FormData();
  formData.append("image", file);

  setStatus("Running prediction...");

  try {
    const response = await fetch("/predict", {
      method: "POST",
      body: formData,
    });

    let payload = {};
    try {
      payload = await response.json();
    } catch (_parseError) {
      setStatus("Server returned an unreadable response.", "error");
      return;
    }

    if (!response.ok) {
      setStatus(payload.error || "Prediction failed.", "error");
      return;
    }

    predictedClassText.textContent = `Class: ${payload.predicted_class}`;

    const entries = Object.entries(payload.probabilities || {});
    entries.sort((a, b) => b[1] - a[1]);

    probabilityList.innerHTML = "";
    entries.forEach(([name, value]) => {
      const li = document.createElement("li");
      if (typeof value === "number") {
        const percent = (value * 100).toFixed(2);
        li.textContent = `${name}: ${percent}%`;
      } else {
        li.textContent = `${name}: --`;
      }
      probabilityList.appendChild(li);
    });

    if (Array.isArray(payload.top_3) && payload.top_3.length > 0) {
      const top3Text = payload.top_3
        .map((item) => `${item.class} (${(item.probability * 100).toFixed(2)}%)`)
        .join(", ");
      setStatus(`Prediction complete. Top 3: ${top3Text}`, "success");
    } else {
      setStatus("Prediction complete.", "success");
    }
  } catch (_error) {
    setStatus("Prediction failed due to a network/server error.", "error");
  }
});
