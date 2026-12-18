#include <stdio.h>
#include <stdlib.h>

typedef struct {
    int epoques;
    float accBefore;
    float accAfter;
    int FN;
    int FP;
    int TN;
    int TP;
    float accMax;
    int epoquesMax;
} Data;

typedef struct {
    float *ranges;
    float step;
} Param;

#define NB_PATHS 3

/*

Param

{
    label:"epoque"
    ranges:{10;1000}
    step:10
}

*/

Data *getResults(char *currentPath, int epoques, float taux, float ratio, int normalized, int stopWhenTrained){
    FILE *fp;
    char path[1035];
    char commande[256];

    Data *res = malloc(sizeof(Data));
    if (res == NULL) {
        perror("Erreur d'allocation");
        return NULL;
    }
    res->epoques = 0;
    res->accBefore = 0;
    res->accAfter = 0;
    res->FN = 0;
    res->FP = 0;
    res->TN = 0;
    res->TP = 0;
    res->accMax = 0;
    res->epoquesMax = 0;

    snprintf(commande, sizeof(commande), "./perceptron %s %d %f %f %d %d 0",currentPath,epoques,taux,ratio,normalized,stopWhenTrained);

    // Ouvre le programme en mode lecture
    fp = popen(commande, "r");
    if (fp == NULL) {
        
        perror("Erreur lors de l'exécution de la commande");
        free(res);
        return NULL;
    }

    if (fgets(path, sizeof(path), fp) == NULL) {
        printf("./perceptron %s %d %f %f %d %d 0\n",currentPath,epoques,taux,ratio,normalized,stopWhenTrained);
        fprintf(stderr, "Erreur : aucune donnée reçue de ./perceptron.\n");
        pclose(fp);
        free(res);
        return NULL;
    }

    int itemsParsed = sscanf(path, "%d;%f;%f;%d;%d;%d;%d;%d;%f", &res->epoques, &res->accBefore, &res->accAfter, &res->FN, &res->FP, &res->TN, &res->TP, &res->epoquesMax, &res->accMax);
    int commandStatus = pclose(fp);
    if (itemsParsed != 9 || commandStatus != 0) {
        fprintf(stderr, "Erreur : sortie invalide de ./perceptron (champs lus : %d, statut : %d).\n", itemsParsed, commandStatus);
        free(res);
        return NULL;
    }

    return res;
}

int main() {

    FILE *csvFile = fopen("resultats_grid_search.csv", "w");
    if (csvFile == NULL) {
        perror("Erreur d'ouverture du fichier CSV");
        return 1;
    }

    fprintf(csvFile, "normalized,ratio,taux,epoques_demandes,epoques_reels,accBefore,accAfter,FN,FP,TN,TP,epoques_max,accMax\n");
    
    int epochMax = 10000;

    float r2[] = {0.05,0.8};
    Param *taux = malloc(sizeof(Param));
    taux->ranges=r2;
    taux->step=0.05;

    float r3[] = {0.01,0.5};
    Param *ratio = malloc(sizeof(Param));
    ratio->ranges=r3;
    ratio->step=0.02;

    float r4[] = {0,1};
    Param *normalized = malloc(sizeof(Param));
    normalized->ranges=r4;
    normalized->step=1;

    char *paths[NB_PATHS] = {"./data/champignons200.csv","./data/champignons200hard.csv","./data/champignons20000.csv"};
    int nbPerD[4] = {200,200,20000};

    for(int l = 0; l<NB_PATHS; l++){
        for(float i = normalized->ranges[0]; i <= normalized->ranges[1]; i += normalized->step) {
            for(float j = ratio->ranges[0]; j <= ratio->ranges[1]; j += ratio->step) {
                for(float k = taux->ranges[0]; k <= taux->ranges[1]; k += taux->step) {
                    int current_epoques = epochMax;
                    float current_taux = k;
                    float current_ratio = j;
                    int current_norm = (int)i;
                    char *current_path = paths[l];
                    int nbChampi = nbPerD[l];
                    int nbChampiTest = nbChampi*current_ratio;

                    Data *res = getResults(current_path,current_epoques, current_taux, current_ratio, current_norm, 1);
                    if (res == NULL) {
                        fclose(csvFile);
                        free(taux);
                        free(ratio);
                        free(normalized);
                        return 1;
                    }

                    // Affichage console
                    printf("Nb Test : %d | Norm: %d | Ratio: %.1f | Taux: %.2f | Ep: %d/%d | Acc After: %.2f | EpoquesMax : %d | AccMax : %.2f | Path : %s\n", 
                        nbChampiTest,current_norm, current_ratio, current_taux, res->epoques, current_epoques, res->accAfter, res->epoquesMax, res->accMax, current_path);

                    // Stockage dans le fichier CSV
                    fprintf(csvFile, "%d,%.2f,%.2f,%d,%d,%.4f,%.4f,%d,%d,%d,%d,%d,%.4f,%d,%s\n",
                            current_norm, current_ratio, current_taux, current_epoques, 
                            res->epoques, res->accBefore, res->accAfter, 
                            res->FN, res->FP, res->TN, res->TP, res->epoquesMax, res->accMax,nbChampiTest,current_path);

                    free(res);
                }
            }
        }
    }

    fclose(csvFile);
    free(taux);
    free(ratio);
    free(normalized);
    
    return 0;
}