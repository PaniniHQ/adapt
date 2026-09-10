package xyz.lepisma.adapt

import android.media.MediaPlayer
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
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.rememberScrollState
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ArrowDropDown
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Pause
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp

@Composable
fun HistoryScreen(
    modifier: Modifier = Modifier,
    controller: TranscriberController,
    refreshKey: Int,
    onOpenSession: (Session) -> Unit,
) {
    val sessions = remember(refreshKey) { controller.listSessions() }

    if (sessions.isEmpty()) {
        Box(modifier = modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
            Text(
                "No recordings yet",
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        return
    }

    LazyColumn(
        modifier = modifier.fillMaxSize(),
        contentPadding = androidx.compose.foundation.layout.PaddingValues(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        items(sessions, key = { it.id }) { session ->
            SessionCard(session = session, onClick = { onOpenSession(session) })
        }
    }
}

@Composable
private fun SessionCard(session: Session, onClick: () -> Unit) {
    Card(
        modifier = Modifier
            .fillMaxWidth()
            .clickable(onClick = onClick),
        shape = RoundedCornerShape(16.dp),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
    ) {
        Column(modifier = Modifier.padding(16.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Text(
                    formatTimestamp(session.startedAtMillis),
                    style = MaterialTheme.typography.titleMedium,
                    color = MaterialTheme.colorScheme.onSurface,
                )
                Text(
                    formatDuration(session.durationMs),
                    style = MaterialTheme.typography.labelLarge,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            if (session.modelName.isNotBlank()) {
                Text(
                    session.modelName,
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.primary,
                )
            }
            Spacer(Modifier.height(6.dp))
            Text(
                session.transcript.ifBlank { "(no speech detected)" },
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                maxLines = 2,
            )
        }
    }
}

@Composable
fun SessionDetailScreen(
    modifier: Modifier = Modifier,
    controller: TranscriberController,
    session: Session,
    onDelete: () -> Unit,
) {
    var isPlaying by remember { mutableStateOf(false) }
    var playbackAvailable by remember { mutableStateOf(true) }
    val mediaPlayer = remember {
        MediaPlayer().apply {
            try {
                setDataSource(session.audioFile.absolutePath)
                prepare()
            } catch (e: Exception) {
                playbackAvailable = false
            }
        }
    }

    DisposableEffect(session.id) {
        mediaPlayer.setOnCompletionListener {
            it.seekTo(0)
            isPlaying = false
        }
        onDispose { mediaPlayer.release() }
    }

    Column(modifier = modifier.fillMaxSize().padding(20.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            IconButton(
                enabled = playbackAvailable,
                onClick = {
                    if (isPlaying) mediaPlayer.pause() else mediaPlayer.start()
                    isPlaying = !isPlaying
                },
                modifier = Modifier
                    .size(56.dp)
                    .background(MaterialTheme.colorScheme.primary, CircleShape),
            ) {
                Icon(
                    imageVector = if (isPlaying) Icons.Filled.Pause else Icons.Filled.PlayArrow,
                    contentDescription = if (isPlaying) "Pause" else "Play recording",
                    tint = Color.White,
                )
            }
            Spacer(Modifier.width(16.dp))
            Column {
                Text(
                    "Recording · " + formatDuration(session.durationMs),
                    style = MaterialTheme.typography.titleMedium,
                    color = MaterialTheme.colorScheme.onBackground,
                )
                if (session.modelName.isNotBlank()) {
                    Text(
                        "Transcribed with " + session.modelName,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }

        Spacer(Modifier.height(20.dp))

        Card(
            modifier = Modifier.fillMaxWidth().weight(1f),
            shape = RoundedCornerShape(20.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        ) {
            SelectionContainer {
                Text(
                    session.transcript.ifBlank { "(no speech detected)" },
                    style = MaterialTheme.typography.bodyLarge,
                    color = MaterialTheme.colorScheme.onSurface,
                    modifier = Modifier
                        .fillMaxSize()
                        .verticalScroll(rememberScrollState())
                        .padding(20.dp),
                )
            }
        }

        Spacer(Modifier.height(16.dp))
        HorizontalDivider()
        Spacer(Modifier.height(16.dp))

        ReplaySection(controller = controller, session = session)

        Spacer(Modifier.height(16.dp))

        OutlinedButton(
            onClick = onDelete,
            modifier = Modifier.fillMaxWidth(),
            colors = androidx.compose.material3.ButtonDefaults.outlinedButtonColors(
                contentColor = MaterialTheme.colorScheme.error,
            ),
        ) {
            Icon(Icons.Filled.Delete, contentDescription = null)
            Spacer(Modifier.width(8.dp))
            Text("Delete recording")
        }
    }
}

/**
 * Re-runs this session's saved audio through a different model, in the same
 * streaming fashion a live recording would use (see [ModelReplayer]) — so a
 * past recording can be judged against a model that didn't exist, or wasn't
 * active, when it was made.
 */
@Composable
private fun ReplaySection(controller: TranscriberController, session: Session) {
    val models = controller.availableModels
    var selectedModel by remember(models) { mutableStateOf(models.firstOrNull()) }
    val replayer = remember { ModelReplayer() }
    DisposableEffect(Unit) { onDispose { replayer.release() } }

    val state = replayer.state
    val isRunning = state == ReplayState.Running

    Column {
        Text(
            "Try another model on this recording",
            style = MaterialTheme.typography.titleMedium,
            color = MaterialTheme.colorScheme.onBackground,
        )
        Spacer(Modifier.height(10.dp))

        if (models.isEmpty()) {
            Text(
                "Add a model in Models to try this recording against it.",
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        } else {
            Row(verticalAlignment = Alignment.CenterVertically) {
                ModelPicker(
                    models = models,
                    selected = selectedModel,
                    enabled = !isRunning,
                    onSelect = { selectedModel = it },
                )
                Spacer(Modifier.width(12.dp))
                if (isRunning) {
                    TextButton(onClick = { replayer.cancel() }) { Text("Stop") }
                } else {
                    TextButton(
                        enabled = selectedModel != null,
                        onClick = { selectedModel?.let { replayer.start(it, session.audioFile) } },
                    ) { Text("Run") }
                }
            }

            if (state != ReplayState.Idle) {
                Spacer(Modifier.height(12.dp))
                LiveTranscriptPanel(
                    modifier = Modifier.fillMaxWidth().height(160.dp),
                    lines = replayer.finalizedLines,
                    partialText = replayer.partialText,
                    isActive = isRunning,
                    activeHint = "Replaying…",
                    idleHint = "",
                )
                if (state is ReplayState.Error) {
                    Spacer(Modifier.height(6.dp))
                    Text(state.message, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodyMedium)
                }
            }
        }
    }
}

@Composable
private fun ModelPicker(
    models: List<ModelEntry>,
    selected: ModelEntry?,
    enabled: Boolean,
    onSelect: (ModelEntry) -> Unit,
) {
    var expanded by remember { mutableStateOf(false) }
    Box {
        OutlinedButton(onClick = { expanded = true }, enabled = enabled) {
            Text(selected?.name ?: "Choose model")
            Spacer(Modifier.width(6.dp))
            Icon(Icons.Filled.ArrowDropDown, contentDescription = null)
        }
        DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
            models.forEach { model ->
                DropdownMenuItem(
                    text = { Text(model.name) },
                    onClick = {
                        expanded = false
                        onSelect(model)
                    },
                )
            }
        }
    }
}
