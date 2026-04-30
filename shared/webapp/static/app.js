const form = document.querySelector("#predict-form");
const modelId = document.querySelector("#model-id");
const modelNote = document.querySelector("#model-note");
const taskType = document.querySelector("#task-type");
const psmiles = document.querySelector("#psmiles");
const pselfies = document.querySelector("#pselfies");
const requestedProperties = document.querySelector("#requested-properties");
const properties = document.querySelector("#properties");
const addProperty = document.querySelector("#add-property");
const statusBox = document.querySelector("#status");
const graphs = document.querySelector("#graphs");
const summary = document.querySelector("#summary");
const rawOutput = document.querySelector("#raw-output");
const runButton = document.querySelector("#run-button");

const DEFAULT_REQUESTED = new Set(["Tg", "YM"]);
const LOCAL_MODEL_ID = "shared-local";
const POLYTAO_MODEL_ID = "polytao-hf";
const TASK_LABELS = {
  STRUCT_TO_PROP: "Structure to property",
  PROP_TO_STRUCT: "Property to structure",
  PARTIAL_TO_STRUCT: "Partial structure + properties to structure",
};

let modelCatalog = [];
let activeModel = null;
let propertyOptions = [];

function optionForName(name) {
  return propertyOptions.find((item) => item.name === name) || propertyOptions[0] || null;
}

function unitForName(name) {
  return optionForName(name)?.units || "";
}

function propertyLabel(option) {
  return option?.label || option?.name || "";
}

function activeModelById(id) {
  return modelCatalog.find((item) => item.id === id) || null;
}

function renderModelOptions() {
  modelId.innerHTML = "";
  modelCatalog.forEach((item) => {
    const option = document.createElement("option");
    option.value = item.id;
    option.textContent = item.label;
    modelId.appendChild(option);
  });
}

function renderTaskOptions() {
  const selected = taskType.value;
  taskType.innerHTML = "";
  (activeModel?.supported_tasks || []).forEach((task) => {
    const option = document.createElement("option");
    option.value = task;
    option.textContent = TASK_LABELS[task] || task;
    if (task === selected) {
      option.selected = true;
    }
    taskType.appendChild(option);
  });
  const supported = new Set(activeModel?.supported_tasks || []);
  if (!supported.has(taskType.value)) {
    taskType.value = activeModel?.default_task || activeModel?.supported_tasks?.[0] || "PROP_TO_STRUCT";
  }
}

function renderRequestedProperties() {
  requestedProperties.innerHTML = "";
  propertyOptions.forEach((option) => {
    const label = document.createElement("label");
    label.className = "property-choice";

    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.value = option.name;
    checkbox.checked = DEFAULT_REQUESTED.has(option.name);

    const span = document.createElement("span");
    span.textContent = propertyLabel(option);

    label.append(checkbox, span);
    requestedProperties.appendChild(label);
  });
}

function syncRowUnits(row) {
  const select = row.querySelector(".prop-name");
  const units = row.querySelector(".prop-units");
  const value = unitForName(select.value);
  units.textContent = value || "unitless";
  units.dataset.units = value;
}

function addPropertyRow(name, value = "") {
  const selected = optionForName(name || propertyOptions[0]?.name);
  const row = document.createElement("div");
  row.className = "property-row";

  const select = document.createElement("select");
  select.className = "prop-name";
  select.setAttribute("aria-label", "Property name");
  propertyOptions.forEach((option) => {
    const item = document.createElement("option");
    item.value = option.name;
    item.textContent = propertyLabel(option);
    if (selected?.name === option.name) {
      item.selected = true;
    }
    select.appendChild(item);
  });

  const valueInput = document.createElement("input");
  valueInput.className = "prop-value";
  valueInput.setAttribute("aria-label", "Property value");
  valueInput.value = value;

  const unit = document.createElement("span");
  unit.className = "prop-units";
  unit.setAttribute("aria-label", "Units");

  const remove = document.createElement("button");
  remove.className = "remove-property";
  remove.type = "button";
  remove.textContent = "Remove";

  select.addEventListener("change", () => syncRowUnits(row));
  remove.addEventListener("click", () => row.remove());
  row.append(select, valueInput, unit, remove);
  properties.appendChild(row);
  syncRowUnits(row);
}

function resetPropertyRowsForModel() {
  properties.innerHTML = "";
  if (activeModel?.id === POLYTAO_MODEL_ID) {
    propertyOptions.forEach((option) => addPropertyRow(option.name, option.default_value || ""));
    return;
  }
  addPropertyRow("Tg", "300");
  addPropertyRow("YM", "1000");
}

function requestedPropertyPayload() {
  return [...requestedProperties.querySelectorAll("input[type='checkbox']:checked")].map((item) => item.value);
}

function propertyPayload() {
  return [...properties.querySelectorAll(".property-row")]
    .map((row) => {
      const name = row.querySelector(".prop-name").value;
      const value = row.querySelector(".prop-value").value.trim();
      const units = row.querySelector(".prop-units").dataset.units || null;
      return { name, value, units };
    })
    .filter((item) => item.name);
}

function updateModelState(resetRows = false) {
  activeModel = activeModelById(modelId.value) || modelCatalog[0] || null;
  propertyOptions = activeModel?.property_options || [];
  renderTaskOptions();
  renderRequestedProperties();
  if (resetRows) {
    resetPropertyRowsForModel();
  }
  const checkpoint = activeModel?.checkpoint ? `Checkpoint: ${activeModel.checkpoint}` : "";
  const supportText = activeModel?.id === POLYTAO_MODEL_ID
    ? "PolyTAO uses the same form layout, but only supports property-to-structure generation from its 15 predefined descriptors."
    : "The local model supports structure-to-property, property-to-structure, and dual-input partial structure + property generation.";
  modelNote.textContent = `${supportText} ${checkpoint}`.trim();
  updateFields();
}

function updateFields() {
  const task = taskType.value;
  const supportsStructure = Boolean(activeModel?.supports_structure);
  const showStructure = supportsStructure && (task === "STRUCT_TO_PROP" || task === "PARTIAL_TO_STRUCT");
  const showRequested = activeModel?.id === LOCAL_MODEL_ID && task === "STRUCT_TO_PROP";
  const showProperties = task === "PROP_TO_STRUCT" || task === "PARTIAL_TO_STRUCT";

  document.querySelectorAll(".structure-field").forEach((field) => {
    field.classList.toggle("hidden", !showStructure);
  });
  document.querySelector(".requested-field")?.classList.toggle("hidden", !showRequested);
  document.querySelector(".properties-field")?.classList.toggle("hidden", !showProperties);
  document.querySelector(".target-field")?.classList.add("hidden");

  addProperty.disabled = !showProperties || activeModel?.id === POLYTAO_MODEL_ID;
}

function requestPayload() {
  return {
    model_id: activeModel?.id || LOCAL_MODEL_ID,
    task_type: taskType.value,
    psmiles: psmiles.value.trim() || null,
    pselfies: pselfies.value.trim() || null,
    requested_properties: requestedPropertyPayload(),
    properties: propertyPayload(),
  };
}

function renderGraphs(data) {
  graphs.innerHTML = "";
  (data.molecule_graphs || []).forEach((item) => {
    const div = document.createElement("div");
    div.className = "graph-item";
    const title = document.createElement("h3");
    title.textContent = item.label;
    div.appendChild(title);
    if (item.svg) {
      const svgWrap = document.createElement("div");
      svgWrap.className = "svg-wrap";
      svgWrap.innerHTML = item.svg;
      div.appendChild(svgWrap);
    } else {
      const error = document.createElement("p");
      error.textContent = item.error || "No molecular graph available.";
      div.appendChild(error);
    }
    const caption = document.createElement("p");
    caption.className = "caption";
    const formula = item.formula ? `; formula: ${item.formula}` : "";
    caption.textContent = `${item.representation}: ${item.text}; RDKit SMILES: ${item.smiles || "n/a"}${formula}`;
    div.appendChild(caption);
    graphs.appendChild(div);
  });
}

function renderSummary(data) {
  summary.innerHTML = "";

  const meta = document.createElement("div");
  meta.className = "result-item";
  meta.textContent = `${data.model_label} on ${data.device}${data.checkpoint ? ` | ${data.checkpoint}` : ""}`;
  summary.appendChild(meta);

  if (data.property_predictions?.length) {
    data.property_predictions.forEach((item) => {
      const div = document.createElement("div");
      div.className = "result-item";
      const units = item.units ? ` ${item.units}` : "";
      div.textContent = `${item.property_name}: ${item.value?.toPrecision?.(6) ?? item.value}${units} (scaled=${item.scaled_value})`;
      summary.appendChild(div);
    });
  }
  const structure = data.parsed_output?.canonical_structure || {};
  Object.entries(structure).forEach(([key, value]) => {
    const div = document.createElement("div");
    div.className = "result-item";
    div.textContent = `${key}: ${value}`;
    summary.appendChild(div);
  });
  const target = data.parsed_output?.target_representation || {};
  Object.entries(target).forEach(([key, value]) => {
    const div = document.createElement("div");
    div.className = "result-item";
    div.textContent = `${key}: ${value}`;
    summary.appendChild(div);
  });
}

async function loadModels() {
  const response = await fetch("/api/models");
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.detail || "Could not load model catalog");
  }
  modelCatalog = data.models || [];
  if (!modelCatalog.length) {
    throw new Error("No models returned by the server");
  }
  renderModelOptions();
  modelId.value = modelCatalog[0].id;
  updateModelState(true);
}

async function runPrediction(event) {
  event.preventDefault();
  statusBox.textContent = "Running...";
  rawOutput.textContent = "";
  summary.innerHTML = "";
  graphs.innerHTML = "";
  runButton.disabled = true;
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(requestPayload()),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Request failed");
    }
    statusBox.textContent = `Loaded ${data.model_label} on ${data.device}`;
    renderGraphs(data);
    renderSummary(data);
    rawOutput.textContent = data.raw_output;
  } catch (error) {
    statusBox.textContent = error.message;
  } finally {
    runButton.disabled = false;
  }
}

async function init() {
  addProperty.disabled = true;
  runButton.disabled = true;
  statusBox.textContent = "Loading model catalog...";
  try {
    await loadModels();
    statusBox.textContent = "Ready";
  } catch (error) {
    statusBox.textContent = error.message;
  } finally {
    runButton.disabled = false;
    updateFields();
  }
}

addProperty.addEventListener("click", () => addPropertyRow(propertyOptions[0]?.name || "Tg", ""));
modelId.addEventListener("change", () => updateModelState(true));
taskType.addEventListener("change", updateFields);
form.addEventListener("submit", runPrediction);

init();
