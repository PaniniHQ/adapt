package xyz.lepisma.adapt

import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ArrowDropDown
import androidx.compose.material.icons.filled.Mic
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp

@Composable
fun RecordScreen(
    modifier: Modifier = Modifier,
    controller: TranscriberController,
    hasAudioPermission: Boolean,
    onRequestAudioPermission: () -> Unit,
    onSessionSaved: () -> Unit,
    onOpenModels: () -> Unit,
) {
    Box(modifier = modifier.fillMaxSize()) {
        when (val state = controller.modelState) {
            ModelState.Loading -> CenteredMessage {
                CircularProgressIndicator(color = MaterialTheme.colorScheme.primary)
                Spacer(Modifier.height(16.dp))
                Text("Loading your model…", color = MaterialTheme.colorScheme.onBackground)
            }
            ModelState.Missing -> ModelMissingCard(controller = controller, onOpenModels = onOpenModels)
            is ModelState.Downloading -> CenteredMessage {
                CircularProgressIndicator(
                    progress = { state.progress.coerceIn(0f, 1f) },
                    color = MaterialTheme.colorScheme.primary,
                )
                Spacer(Modifier.height(16.dp))
                Text(
                    "Downloading default model… ${(state.progress.coerceIn(0f, 1f) * 100).toInt()}%",
                    color = MaterialTheme.colorScheme.onBackground,
                )
            }
            is ModelState.Error -> CenteredMessage {
                Text(
                    "Couldn't load the model",
                    style = MaterialTheme.typography.titleMedium,
                    color = MaterialTheme.colorScheme.onBackground,
                )
                Spacer(Modifier.height(8.dp))
                Text(state.message, color = MaterialTheme.colorScheme.onSurfaceVariant, textAlign = TextAlign.Center)
                Spacer(Modifier.height(20.dp))
                Button(onClick = onOpenModels) { Text("Manage models") }
            }
            ModelState.Ready -> ReadyRecordUi(
                controller = controller,
                hasAudioPermission = hasAudioPermission,
                onRequestAudioPermission = onRequestAudioPermission,
                onSessionSaved = onSessionSaved,
                onOpenModels = onOpenModels,
            )
        }
    }
}

@Composable
private fun CenteredMessage(content: @Composable () -> Unit) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(32.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center,
    ) { content() }
}

@Composable
private fun ModelMissingCard(controller: TranscriberController, onOpenModels: () -> Unit) {
    CenteredMessage {
        Text(
            "No models yet",
            style = MaterialTheme.typography.titleLarge,
            color = MaterialTheme.colorScheme.onBackground,
        )
        Spacer(Modifier.height(12.dp))
        Text(
            "Add your fine-tuned Moonshine streaming export from Models, or push it to:",
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            textAlign = TextAlign.Center,
        )
        Spacer(Modifier.height(8.dp))
        Card(colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface)) {
            SelectionContainer {
                Text(
                    controller.modelRepository.modelsRoot.absolutePath + "/<name>/",
                    modifier = Modifier.padding(12.dp),
                    color = MaterialTheme.colorScheme.onSurface,
                )
            }
        }
        Spacer(Modifier.height(8.dp))
        Text(
            "Required files: " + ModelRepository.DISPLAY_REQUIRED_FILES.joinToString(", "),
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            textAlign = TextAlign.Center,
        )
        Spacer(Modifier.height(20.dp))
        Button(onClick = onOpenModels) {
            Text("Add a model")
        }
        Spacer(Modifier.height(8.dp))
        TextButton(onClick = { controller.downloadDefaultModel() }) {
            Text("Or download the stock tiny model (~50 MB)")
        }
        Spacer(Modifier.height(4.dp))
        TextButton(onClick = { controller.initialize() }) {
            Text("Check again")
        }
    }
}

@Composable
private fun ReadyRecordUi(
    controller: TranscriberController,
    hasAudioPermission: Boolean,
    onRequestAudioPermission: () -> Unit,
    onSessionSaved: () -> Unit,
    onOpenModels: () -> Unit,
) {
    val isRecording = controller.isRecording
    val partialText = controller.partialText
    val elapsedMs = controller.recordingElapsedMs
    val compareEnabled = controller.compareEnabled
    val hasContent = controller.finalizedLines.isNotEmpty() || partialText.isNotEmpty() ||
        controller.compareFinalizedLines.isNotEmpty() || controller.comparePartialText.isNotEmpty()

    Column(modifier = Modifier.fillMaxSize()) {
        ModelSwitcher(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 20.dp, vertical = 8.dp),
            controller = controller,
            enabled = !isRecording,
            onOpenModels = onOpenModels,
        )

        if (controller.availableModels.size >= 2) {
            CompareModeRow(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 20.dp),
                controller = controller,
                enabled = !isRecording,
            )
        }

        if (compareEnabled) {
            Column(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth()
                    .padding(horizontal = 20.dp, vertical = 8.dp),
            ) {
                LabeledTranscriptPanel(
                    modifier = Modifier.weight(1f).fillMaxWidth(),
                    label = controller.activeModel?.name ?: "Model A",
                    lines = controller.finalizedLines,
                    partialText = partialText,
                    isActive = isRecording,
                )
                Spacer(Modifier.height(10.dp))
                LabeledTranscriptPanel(
                    modifier = Modifier.weight(1f).fillMaxWidth(),
                    label = controller.compareModel?.name ?: "Pick a second model above",
                    lines = controller.compareFinalizedLines,
                    partialText = controller.comparePartialText,
                    isActive = isRecording && controller.compareModelState == ModelState.Ready,
                )
            }
        } else {
            LiveTranscriptPanel(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth()
                    .padding(horizontal = 20.dp, vertical = 12.dp),
                lines = controller.finalizedLines,
                partialText = partialText,
                isActive = isRecording,
            )
        }

        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(bottom = 40.dp, top = 8.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            Text(
                text = when {
                    !hasAudioPermission -> "Microphone access needed"
                    isRecording -> formatDuration(elapsedMs)
                    hasContent -> "Saved · tap to record again"
                    else -> "Tap to start listening"
                },
                style = MaterialTheme.typography.titleMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Spacer(Modifier.height(20.dp))
            RecordButton(
                isRecording = isRecording,
                onClick = {
                    when {
                        !hasAudioPermission -> onRequestAudioPermission()
                        isRecording -> controller.stopRecording { onSessionSaved() }
                        else -> controller.startRecording()
                    }
                },
            )
        }
    }
}

@Composable
private fun LabeledTranscriptPanel(
    modifier: Modifier = Modifier,
    label: String,
    lines: List<String>,
    partialText: String,
    isActive: Boolean,
) {
    Column(modifier = modifier) {
        Text(
            label,
            style = MaterialTheme.typography.labelLarge,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.padding(bottom = 4.dp),
        )
        LiveTranscriptPanel(
            modifier = Modifier.weight(1f).fillMaxWidth(),
            lines = lines,
            partialText = partialText,
            isActive = isActive,
        )
    }
}

/**
 * Opt-in live A/B: runs a second model on the same mic audio as it's
 * captured, so two fine-tunes can be judged on one take instead of guessing
 * from two separate recordings. Off by default and disabled while recording
 * (like [ModelSwitcher]) — see [TranscriberController.captureLoop] for why
 * this is strictly slower than normal single-model capture, which is also
 * why it's never the default and always shown with the warning below.
 */
@Composable
private fun CompareModeRow(
    modifier: Modifier = Modifier,
    controller: TranscriberController,
    enabled: Boolean,
) {
    val compareEnabled = controller.compareEnabled

    Column(modifier = modifier) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(
                "Compare two models",
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.weight(1f),
            )
            Switch(
                checked = compareEnabled,
                onCheckedChange = { controller.enableCompare(it) },
                enabled = enabled,
            )
        }
        if (compareEnabled) {
            Spacer(Modifier.height(4.dp))
            ComparePicker(controller = controller, enabled = enabled)
            Spacer(Modifier.height(6.dp))
            Text(
                "Runs a second model live on the same audio. Slower and " +
                    "more memory-hungry than normal use — the timing here " +
                    "isn't representative of real transcription speed.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

@Composable
private fun ComparePicker(controller: TranscriberController, enabled: Boolean) {
    var expanded by remember { mutableStateOf(false) }
    val models = controller.availableModels
    val selected = controller.compareModel
    val state = controller.compareModelState

    Row(verticalAlignment = Alignment.CenterVertically) {
        Box {
            TextButton(onClick = { if (enabled) expanded = true }, enabled = enabled) {
                Text(selected?.name ?: "Choose second model")
                Spacer(Modifier.width(4.dp))
                Icon(Icons.Filled.ArrowDropDown, contentDescription = null)
            }
            DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
                models.forEach { model ->
                    DropdownMenuItem(
                        text = { Text(model.name) },
                        onClick = {
                            expanded = false
                            controller.pickCompareModel(model)
                        },
                    )
                }
            }
        }
        when (state) {
            ModelState.Loading -> {
                Spacer(Modifier.width(8.dp))
                CircularProgressIndicator(modifier = Modifier.size(16.dp), strokeWidth = 2.dp)
            }
            is ModelState.Error -> {
                Spacer(Modifier.width(8.dp))
                Text(state.message, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall)
            }
            else -> Unit
        }
    }
}

@Composable
private fun ModelSwitcher(
    modifier: Modifier = Modifier,
    controller: TranscriberController,
    enabled: Boolean,
    onOpenModels: () -> Unit,
) {
    var expanded by remember { mutableStateOf(false) }
    val models = controller.availableModels
    val active = controller.activeModel

    Box(modifier = modifier, contentAlignment = Alignment.Center) {
        Surface(
            onClick = { if (enabled) expanded = true },
            enabled = enabled,
            shape = RoundedCornerShape(50),
            color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.5f),
        ) {
            Row(
                modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    active?.name ?: "No model",
                    style = MaterialTheme.typography.labelLarge,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Spacer(Modifier.width(4.dp))
                Icon(
                    Icons.Filled.ArrowDropDown,
                    contentDescription = "Switch model",
                    tint = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.size(18.dp),
                )
            }
        }
        DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
            models.forEach { model ->
                DropdownMenuItem(
                    text = { Text(model.name) },
                    onClick = {
                        expanded = false
                        controller.switchModel(model.id)
                    },
                )
            }
            DropdownMenuItem(
                text = { Text("Manage models…") },
                onClick = {
                    expanded = false
                    onOpenModels()
                },
            )
        }
    }
}

@Composable
private fun RecordButton(isRecording: Boolean, onClick: () -> Unit) {
    val transition = rememberInfiniteTransition(label = "pulse")
    val pulseScale by transition.animateFloat(
        initialValue = 1f,
        targetValue = 1.6f,
        animationSpec = infiniteRepeatable(tween(1400), repeatMode = RepeatMode.Restart),
        label = "pulseScale",
    )
    val pulseAlpha by transition.animateFloat(
        initialValue = 0.35f,
        targetValue = 0f,
        animationSpec = infiniteRepeatable(tween(1400), repeatMode = RepeatMode.Restart),
        label = "pulseAlpha",
    )

    Box(contentAlignment = Alignment.Center, modifier = Modifier.size(140.dp)) {
        if (isRecording) {
            Box(
                modifier = Modifier
                    .size(96.dp * pulseScale)
                    .background(MaterialTheme.colorScheme.error.copy(alpha = pulseAlpha), CircleShape)
            )
        }
        Box(
            modifier = Modifier
                .size(96.dp)
                .clickable(onClick = onClick)
                .background(
                    if (isRecording) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.primary,
                    CircleShape,
                ),
            contentAlignment = Alignment.Center,
        ) {
            Icon(
                imageVector = if (isRecording) Icons.Filled.Stop else Icons.Filled.Mic,
                contentDescription = if (isRecording) "Stop recording" else "Start recording",
                tint = Color.White,
                modifier = Modifier.size(40.dp),
            )
        }
    }
}
