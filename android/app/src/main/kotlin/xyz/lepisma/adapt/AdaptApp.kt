package xyz.lepisma.adapt

import androidx.compose.animation.AnimatedContent
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.History
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material3.CenterAlignedTopAppBar
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier

private sealed interface Screen {
    data object Record : Screen
    data object History : Screen
    data object Models : Screen
    data object About : Screen
    data class Detail(val session: Session) : Screen
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun AdaptApp(
    controller: TranscriberController,
    hasAudioPermission: Boolean,
    onRequestAudioPermission: () -> Unit,
) {
    var screen by remember { mutableStateOf<Screen>(Screen.Record) }
    var historyVersion by remember { mutableIntStateOf(0) }

    Scaffold(
        topBar = {
            CenterAlignedTopAppBar(
                title = {
                    Text(
                        when (val s = screen) {
                            Screen.Record -> "Adapt"
                            Screen.History -> "Past sessions"
                            Screen.Models -> "Models"
                            Screen.About -> "About Adapt"
                            is Screen.Detail -> formatTimestamp(s.session.startedAtMillis)
                        }
                    )
                },
                navigationIcon = {
                    if (screen != Screen.Record) {
                        IconButton(onClick = {
                            screen = if (screen is Screen.Detail) Screen.History else Screen.Record
                        }) {
                            Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = "Back")
                        }
                    }
                },
                actions = {
                    if (screen == Screen.Record) {
                        IconButton(onClick = { screen = Screen.About }) {
                            Icon(Icons.Filled.Info, contentDescription = "About")
                        }
                        IconButton(onClick = { screen = Screen.Models }) {
                            Icon(Icons.Filled.Tune, contentDescription = "Models")
                        }
                        IconButton(onClick = {
                            historyVersion++
                            screen = Screen.History
                        }) {
                            Icon(Icons.Filled.History, contentDescription = "Past sessions")
                        }
                    }
                },
                colors = TopAppBarDefaults.centerAlignedTopAppBarColors(
                    containerColor = MaterialTheme.colorScheme.background,
                ),
            )
        },
        containerColor = MaterialTheme.colorScheme.background,
    ) { innerPadding ->
        AnimatedContent(targetState = screen, label = "screen") { target ->
            when (target) {
                Screen.Record -> RecordScreen(
                    modifier = Modifier.padding(innerPadding),
                    controller = controller,
                    hasAudioPermission = hasAudioPermission,
                    onRequestAudioPermission = onRequestAudioPermission,
                    onSessionSaved = { historyVersion++ },
                    onOpenModels = { screen = Screen.Models },
                )
                Screen.History -> HistoryScreen(
                    modifier = Modifier.padding(innerPadding),
                    controller = controller,
                    refreshKey = historyVersion,
                    onOpenSession = { screen = Screen.Detail(it) },
                )
                Screen.Models -> ModelsScreen(
                    modifier = Modifier.padding(innerPadding),
                    controller = controller,
                )
                Screen.About -> AboutScreen(modifier = Modifier.padding(innerPadding))
                is Screen.Detail -> SessionDetailScreen(
                    modifier = Modifier.padding(innerPadding),
                    controller = controller,
                    session = target.session,
                    onDelete = {
                        controller.deleteSession(target.session)
                        historyVersion++
                        screen = Screen.History
                    },
                )
            }
        }
    }
}
