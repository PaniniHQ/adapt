package xyz.lepisma.adapt

import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp

/**
 * A one-screen explainer for what this app actually is — there's otherwise
 * nothing in the UI itself that says "this is a personalization experiment,"
 * only screens that assume you already know. Static copy on purpose: it
 * describes the project, not any one model's results (see README.org for
 * those).
 */
@Composable
fun AboutScreen(modifier: Modifier = Modifier) {
    Column(
        modifier = modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(20.dp),
    ) {
        Text(
            "What this is",
            style = MaterialTheme.typography.titleMedium,
            color = MaterialTheme.colorScheme.onBackground,
        )
        Gap()
        Text(
            "Adapt is a demo for on-device ASR personalization: fine-tuning " +
                "a small Moonshine Streaming model on one person's own " +
                "voice, then running the result live on-device, to see how " +
                "much a few minutes of a user's own speech can close the " +
                "accuracy gap for accents or languages the base model " +
                "wasn't tuned for.",
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Gap(16.dp)
        HorizontalDivider()
        Gap(16.dp)

        Text(
            "Where models come from",
            style = MaterialTheme.typography.titleMedium,
            color = MaterialTheme.colorScheme.onBackground,
        )
        Gap()
        Text(
            "Every model here is a Moonshine Streaming checkpoint, either " +
                "the stock release or a LoRA fine-tune trained on someone's " +
                "voice recordings using this project's training scripts, " +
                "then exported and quantized to the .ort graphs this app " +
                "loads. The app itself never trains anything — Models just " +
                "manages named exports someone else (or a desktop run) " +
                "produced.",
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Gap(16.dp)
        HorizontalDivider()
        Gap(16.dp)

        Text(
            "Why compare models",
            style = MaterialTheme.typography.titleMedium,
            color = MaterialTheme.colorScheme.onBackground,
        )
        Gap()
        Text(
            "The point of keeping several named models around — and of " +
                "History's \"try another model\" and Record's \"compare two " +
                "models\" — is to make a fine-tune's effect audible and " +
                "readable side by side, on the same recording, rather than " +
                "trusting a WER number in isolation.",
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

@Composable
private fun Gap(height: Dp = 8.dp) {
    Spacer(Modifier.height(height))
}
