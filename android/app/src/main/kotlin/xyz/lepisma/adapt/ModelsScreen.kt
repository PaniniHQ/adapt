package xyz.lepisma.adapt

import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.clickable
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Edit
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ModelsScreen(
    modifier: Modifier = Modifier,
    controller: TranscriberController,
) {
    val models = controller.availableModels
    val activeId = controller.activeModel?.id

    LaunchedEffect(Unit) { controller.rescanModels() }

    var pendingTreeUri by remember { mutableStateOf<Uri?>(null) }
    var importing by remember { mutableStateOf(false) }
    var importError by remember { mutableStateOf<String?>(null) }
    var renameTarget by remember { mutableStateOf<ModelEntry?>(null) }
    var deleteTarget by remember { mutableStateOf<ModelEntry?>(null) }

    val pickDirectory = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
        if (uri != null) pendingTreeUri = uri
    }

    Column(modifier = modifier.fillMaxSize().padding(20.dp)) {
        if (models.isEmpty()) {
            Box(
                modifier = Modifier.weight(1f).fillMaxWidth(),
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    "No models yet. Add one from a folder containing the exported model files.",
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    textAlign = TextAlign.Center,
                    modifier = Modifier.padding(24.dp),
                )
            }
        } else {
            LazyColumn(
                modifier = Modifier.weight(1f).fillMaxWidth(),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                items(models, key = { it.id }) { model ->
                    ModelRow(
                        model = model,
                        isActive = model.id == activeId,
                        onSetActive = { controller.switchModel(model.id) },
                        onRename = { renameTarget = model },
                        onDelete = { deleteTarget = model },
                    )
                }
            }
        }

        val downloadState = controller.modelState as? ModelState.Downloading

        Spacer(Modifier.height(16.dp))
        Button(
            onClick = { pickDirectory.launch(null) },
            modifier = Modifier.fillMaxWidth(),
            enabled = !importing && downloadState == null,
        ) {
            Icon(Icons.Filled.Add, contentDescription = null)
            Spacer(Modifier.width(8.dp))
            Text(if (importing) "Importing…" else "Add model from folder")
        }
        Spacer(Modifier.height(8.dp))
        TextButton(
            onClick = { controller.downloadDefaultModel() },
            modifier = Modifier.fillMaxWidth(),
            enabled = downloadState == null && !importing,
        ) {
            Text(
                if (downloadState != null) {
                    "Downloading stock model… ${(downloadState.progress.coerceIn(0f, 1f) * 100).toInt()}%"
                } else {
                    "Download stock tiny model (~50 MB)"
                },
            )
        }
    }

    val treeUri = pendingTreeUri
    if (treeUri != null) {
        AddModelDialog(
            defaultName = "Model ${models.size + 1}",
            onConfirm = { name, arch ->
                importing = true
                controller.importModel(treeUri, name, arch) { result ->
                    importing = false
                    pendingTreeUri = null
                    result.onFailure { importError = it.message ?: "Import failed" }
                }
            },
            onDismiss = { pendingTreeUri = null },
        )
    }

    val renaming = renameTarget
    if (renaming != null) {
        RenameModelDialog(
            currentName = renaming.name,
            onConfirm = { newName ->
                controller.renameModel(renaming.id, newName)
                renameTarget = null
            },
            onDismiss = { renameTarget = null },
        )
    }

    val deleting = deleteTarget
    if (deleting != null) {
        AlertDialog(
            onDismissRequest = { deleteTarget = null },
            title = { Text("Delete \"${deleting.name}\"?") },
            text = { Text("This removes the model's files from the device. This can't be undone.") },
            confirmButton = {
                TextButton(onClick = {
                    controller.deleteModel(deleting.id)
                    deleteTarget = null
                }) { Text("Delete") }
            },
            dismissButton = { TextButton(onClick = { deleteTarget = null }) { Text("Cancel") } },
        )
    }

    val error = importError
    if (error != null) {
        AlertDialog(
            onDismissRequest = { importError = null },
            title = { Text("Couldn't add model") },
            text = { Text(error) },
            confirmButton = { TextButton(onClick = { importError = null }) { Text("OK") } },
        )
    }
}

@Composable
private fun ModelRow(
    model: ModelEntry,
    isActive: Boolean,
    onSetActive: () -> Unit,
    onRename: () -> Unit,
    onDelete: () -> Unit,
) {
    val sizeLabel = remember(model.id) {
        val bytes = model.dir.walkTopDown().filter { it.isFile }.sumOf { it.length() }
        formatBytes(bytes)
    }
    Card(
        modifier = Modifier.fillMaxWidth().clickable(onClick = onSetActive),
        shape = RoundedCornerShape(16.dp),
        colors = CardDefaults.cardColors(
            containerColor = if (isActive) {
                MaterialTheme.colorScheme.primary.copy(alpha = 0.14f)
            } else {
                MaterialTheme.colorScheme.surface
            },
        ),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth().padding(16.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(
                        model.name,
                        style = MaterialTheme.typography.titleMedium,
                        color = MaterialTheme.colorScheme.onSurface,
                    )
                    if (isActive) {
                        Spacer(Modifier.width(6.dp))
                        Icon(
                            Icons.Filled.CheckCircle,
                            contentDescription = "Active",
                            tint = MaterialTheme.colorScheme.primary,
                            modifier = Modifier.height(16.dp),
                        )
                    }
                }
                Text(
                    ModelRepository.archLabel(model.arch) + " streaming · " + sizeLabel,
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            IconButton(onClick = onRename) {
                Icon(Icons.Filled.Edit, contentDescription = "Rename")
            }
            IconButton(onClick = onDelete) {
                Icon(Icons.Filled.Delete, contentDescription = "Delete")
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun AddModelDialog(
    defaultName: String,
    onConfirm: (name: String, arch: Int) -> Unit,
    onDismiss: () -> Unit,
) {
    var name by remember { mutableStateOf(defaultName) }
    var arch by remember { mutableStateOf(ModelRepository.DEFAULT_ARCH) }

    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Name this model") },
        text = {
            Column {
                OutlinedTextField(
                    value = name,
                    onValueChange = { name = it },
                    singleLine = true,
                    label = { Text("Name") },
                    modifier = Modifier.fillMaxWidth(),
                )
                Spacer(Modifier.height(16.dp))
                Text("Size", style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.onSurfaceVariant)
                Spacer(Modifier.height(8.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    ModelRepository.STREAMING_ARCHS.forEach { (label, value) ->
                        FilterChip(selected = arch == value, onClick = { arch = value }, label = { Text(label) })
                    }
                }
            }
        },
        confirmButton = {
            TextButton(
                onClick = { onConfirm(name.ifBlank { defaultName }, arch) },
            ) { Text("Add") }
        },
        dismissButton = { TextButton(onClick = onDismiss) { Text("Cancel") } },
    )
}

@Composable
private fun RenameModelDialog(
    currentName: String,
    onConfirm: (String) -> Unit,
    onDismiss: () -> Unit,
) {
    var name by remember { mutableStateOf(currentName) }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Rename model") },
        text = {
            OutlinedTextField(
                value = name,
                onValueChange = { name = it },
                singleLine = true,
                label = { Text("Name") },
                modifier = Modifier.fillMaxWidth(),
            )
        },
        confirmButton = {
            TextButton(onClick = { onConfirm(name.ifBlank { currentName }) }) { Text("Save") }
        },
        dismissButton = { TextButton(onClick = onDismiss) { Text("Cancel") } },
    )
}
