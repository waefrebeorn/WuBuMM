# Simple Inpainting Tutorial With Multiple Ways to Organize Your Nodes

_query: inpainting_

Credit for masking information: 

Ferniclestix on YouTube: youtube[.]com/watch?v=g9JXx4ik_rc

Note: I added some information on how to keep the nodes organized in various ways. Hope this was helpful! Always open to feedback/questions. 

English

This is a simple inpainting familiarization workflow. It is meant to be very simple to demonstrate the idea and be expanded upon with more complex workflows. 

1. After all the nodes are installed, put in a simple positive and negative prompt with a fixed seed. 

2. Copy and paste the output image into the load image (as mask) node. 

3. Right click the mask image and open in MaskEditor. Paint the areas you want to adjust. 

4. Between two KSampler nodes, create a set latent noise mask and link sampler 1 and sampler 2 through the samples and latent points. 

5. Connect your load image (as mask) to the mask point in the noise mask. 

6. Make sure you have VAE Decoders for each sampler if you want to see the image at each of the stages. 

Français

Voici un flux de travail simple pour se familiariser avec l'inpainting. Il est conçu pour être très simple afin de démontrer l'idée et peut être étendu avec des flux de travail plus complexes.

1. Après avoir installé tous les nœuds, insérez une invite positive et négative simple avec une graine fixe.

2. Copiez et collez l'image de sortie dans le nœud de chargement de l'image (comme masque).

3. Faites un clic droit sur l'image de masque et ouvrez-la dans MaskEditor. Peignez les zones que vous souhaitez ajuster.

4. Entre deux nœuds KSampler, créez un masque de bruit latent et liez le sampler 1 et le sampler 2 à travers les échantillons et les points latents.

5. Connectez votre image chargée (comme masque) au point de masque dans le masque de bruit.

6. Assurez-vous d'avoir des décodeurs VAE pour chaque sampler si vous souhaitez voir l'image à chaque étape.

Espanol

Este es un flujo de trabajo simple de familiarización con el inpainting. Está diseñado para ser muy sencillo y demostrar la idea, pudiendo expandirse con flujos de trabajo más complejos.

1. Después de instalar todos los nodos, introduce una indicación positiva y negativa simple con una semilla fija.

2. Copia y pega la imagen de salida en el nodo de cargar imagen (como máscara).

3. Haz clic derecho en la imagen de la máscara y ábrela en MaskEditor. Pinta las áreas que deseas ajustar.

4. Entre dos nodos KSampler, crea una máscara de ruido latente y enlaza el sampler 1 y el sampler 2 a través de las muestras y los puntos latentes.

5. Conecta tu imagen cargada (como máscara) al punto de máscara en la máscara de ruido.

6. Asegúrate de tener decodificadores VAE para cada sampler si deseas ver la imagen en cada una de las etapas.
