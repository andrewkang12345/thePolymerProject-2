const form = document.querySelector("#predict-form");
const taskType = document.querySelector("#task-type");
const psmiles = document.querySelector("#psmiles");
const pselfies = document.querySelector("#pselfies");
const targetRepresentation = document.querySelector("#target-representation");
const requestedProperties = document.querySelector("#requested-properties");
const propertyList = document.querySelector("#property-list");
const addProperty = document.querySelector("#add-property");
const statusText = document.querySelector("#status");
const deviceText = document.querySelector("#device");
const summary = document.querySelector("#summary");
const rawOutput = document.querySelector("#raw-output");

const structureFields = document.querySelectorAll(".structure-field");
const translateFields = document.querySelectorAll(".translate-field");
const propertyRequestFields = document.querySelectorAll(".property-request-field");
const propertyInputFields = document.querySelectorAll(".property-input-field");

function addPropertyRow(name = "Tg", value = "350", units = "K") {
  const row = document.createElement("div");
  row.className = "property-row";
  row.innerHTML = `
    <input class="property-name" aria-label="Property name" value="${name}" />
    <input class="property-value" aria-label="Property value" value="${value}" />
    <input class="property-units" aria-label="Units" value="${units}" />
    <button type="button" aria-label="Remove property">X</button>
  `;
  row.querySelector("button").addEventListener("click", () => row.remove());
  propertyList.appendChild(row);
}

function setVisible(nodes, visible) {
  nodes.forEach((node) => node.classList.toggle("hidden", !visible));
}

function syncTaskFields() {
  const task = taskType.value;
  setVisible(structureFields, task !== "PROP_TO_STRUCT");
  setVisible(translateFields, task === "REP_TRANSLATE");
  setVisible(propertyRequestFields, task === "STRUCT_TO_PROP");
  setVisible(propertyInputFields, task === "PROP_TO_STRUCT");
  if (task === "REP_TRANSLATE" && psmiles.value.trim()) {
    targetRepresentation.value = "pselfies";
  }
}

function propertiesPayload() {
  return [...propertyList.querySelectorAll(".property-row")]
    .map((row) => ({
      name: row.querySelector(".property-name").value.trim(),
      value: row.querySelector(".property-value").value.trim(),
      units: row.querySelector(".property-units").value.trim() || null,
    }))
    .filter((item) => item.name);
}

function requestedPropertyNames() {
  return requestedProperties.value
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean);
}

function renderResult(data) {
  deviceText.textContent = data.device || "";
  summary.innerHTML = "";

  if (data.property_predictions && data.property_predictions.length) {
    data.property_predictions.forEach((item) => {
      const node = document.createElement("div");
      node.className = "result-item";
      const value = item.value === null ? "Unavailable" : Number(item.value).toPrecision(6);
      node.innerHTML = `<strong>${item.property_name || "property"}</strong>${value}${item.units ? ` ${item.units}` : ""}`;
      summary.appendChild(node);
    });
  }

  const parsed = data.parsed_output || {};
  const structures = parsed.canonical_structure || {};
  Object.entries(structures).forEach(([key, value]) => {
    const node = document.createElement("div");
    node.className = "result-item";
    node.innerHTML = `<strong>${key}</strong>${value || "No structure returned"}`;
    summary.appendChild(node);
  });

  const target = parsed.target_representation || {};
  Object.entries(target).forEach(([key, value]) => {
    const node = document.createElement("div");
    node.className = "result-item";
    node.innerHTML = `<strong>${key}</strong>${value || "No representation returned"}`;
    summary.appendChild(node);
  });

  rawOutput.textContent = data.raw_output || JSON.stringify(data, null, 2);
}

async function runPrediction(event) {
  event.preventDefault();
  statusText.textContent = "Running";
  summary.innerHTML = "";
  rawOutput.textContent = "";

  const payload = {
    task_type: taskType.value,
    psmiles: psmiles.value.trim() || null,
    pselfies: pselfies.value.trim() || null,
    target_representation: targetRepresentation.value,
    requested_properties: requestedPropertyNames(),
    properties: propertiesPayload(),
  };

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Request failed");
    }
    statusText.textContent = "Done";
    renderResult(data);
  } catch (error) {
    statusText.textContent = "Error";
    rawOutput.textContent = error.message;
  }
}

addProperty.addEventListener("click", () => addPropertyRow("", "", ""));
taskType.addEventListener("change", syncTaskFields);
form.addEventListener("submit", runPrediction);

addPropertyRow("Tg", "350", "K");
addPropertyRow("YM", "2500", "MPa");
syncTaskFields();
