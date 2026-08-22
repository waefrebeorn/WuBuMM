    for (int i = 0; i < LATENT_CH * len; i++) {
        float x0 = cl[i] + sigma * vel[i];
        cl[i] = r * cl[i] + (1.0f - r) * x0;
    }
    memcpy(latent + start * LATENT_CH * sizeof(float), cl, LATENT_CH * len * sizeof(float));
    free(cl); free(cc);
}

clock_t t5 = clock();
printf("    Done: %.1f s\n\n", (double)(t5-t4)/CLOCKS_PER_SEC);

free(vel); free(condition); free(latent);
wubumm_sampler_destroy(sampler);
wubumm_flowmodel_close(flow);

/* Vocode */
printf("[5] Vocoding (CPU)...\n");
int total_samples = N_FRAMES * 512;
float *audio = calloc(total_samples, sizeof(float));
float *weight = calloc(total_samples, sizeof(float));
int chunk_f = 64;

clock_t t6 = clock();
int nc = 0;
for (int s = 0; s < N_FRAMES; s += chunk_f) {
    int len = chunk_f;
    if (s + len > N_FRAMES) len = N_FRAMES - s;
    float *cl = malloc(LATENT_CH * len * sizeof(float));
    for (int c = 0; c < LATENT_CH; c++)
        memcpy(cl + c*len, latent + c*N_FRAMES + s, len*sizeof(float));
    float ca[65536] = {0};
    int ns = wubumm_vocoder_decode(voc, cl, ca, len);
    int ov = 256;
    for (int i = 0; i < ns && (s*512+i) < total_samples; i++) {
        float w = 1.0f;
        if (i < ov && s > 0) w = (float)i/256.0f;
        audio[s*512+i] += ca[i] * w;
        weight[s*512+i] += w;
    }
    free(cl);
    nc++;
    printf("\r    Chunks: %d/%d", nc, (N_FRAMES+chunk_f-1)/chunk_f);
}
for (int i = 0; i < total_samples; i++)
    if (weight[i] > 0) audio[i] /= weight[i];
clock_t t7 = clock();
printf("\r    Done: %.1f s\n\n", (double)(t7-t6)/CLOCKS_PER_SEC);

/* Verify */
int finite = 1; double rms = 0;
for (int i = 0; i < total_samples; i++) {
    if (!isfinite(audio[i])) finite = 0;
    rms += (double)audio[i]*audio[i];
}
rms = sqrt(rms / total_samples);
printf("Audio: finite=%d rms=%.6f samples=%d (%.1fs)\n\n",
       finite, rms, total_samples, (float)total_samples/44100.0f);

printf("[6] Saving to %s...\n", out);
save_wav(out, audio, total_samples, 44100);
printf("    Done!\n");

printf("\n=== E2E COMPLETE: %s ===\n", out);
printf("Duration: %.1f seconds | GPU flow matching: YES\n", (float)total_samples/44100.0f);

free(audio); free(weight); free(latent);
wubumm_vocoder_destroy(voc);
wubumm_gpu_destroy(gpu);
return 0;
}
