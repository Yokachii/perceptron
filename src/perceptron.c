#include "../include/perceptron.h"
#include <stdlib.h>

Perceptron *new_perceptron(int dim, float taux){
    Perceptron *n_perceptron = malloc(sizeof(Perceptron));

    n_perceptron->b = 0;
    n_perceptron->dim = dim;
    n_perceptron->taux = taux;

    float *poids = malloc(sizeof(float)*dim);

    for(int i = 0; i<dim; i++){
        poids[i]=0;
    }

    n_perceptron->poids=poids;

    return n_perceptron;
};


void free_perceptron(Perceptron *p){
    free(p->poids);
    free(p);
};

void display_perceptron(Perceptron p){
    float b = p.b;
    float taux = p.taux;
    int dim = p.dim;
    printf("Taux : %.2f\nBiais : %.2f\nDim : %d\n[\n",taux,b,dim);
    for(int i = 0; i<dim; i++){
        printf("%.2f, ",p.poids[i]);
    }
    printf("\n]\n\n");
};

float prediction(Perceptron p, float* x){
    int dim=p.dim;
    float res = 0;
    for(int i = 0; i<dim-1; i++){
        float Wi = p.poids[i];
        float Xi = x[i];
        res += Xi*Wi;
    }
    float z =res + p.b;
    return sigmoide(z);
}

void update(Perceptron *p, float *tab){
    int dim=p->dim;
    int label = tab[dim-1];
    float y = prediction(*p,tab);
    for(int i = 0; i<dim-1; i++){
        float Wi = p->poids[i];
        float Xi = tab[i];
        p->poids[i] = Wi + (p->taux)*(label - y)*Xi;
    }
    p->b = p->b + (p->taux)*(label - y);
}

int train(Perceptron *p, int nb_epoques, Dataset *d, Dataset *dt, int breakIfTrained, int *nb_epoques_max, float *acc_max, int hOut){
    float bestAcc = calc_acc(p, dt);
    int bestAccEp = 0;
    *acc_max = bestAcc;
    *nb_epoques_max = bestAccEp;

    if(breakIfTrained && bestAcc == 1) {
        return 0;
    }

    for(int i = 0; i < nb_epoques; i++){
        shuffle(d);

        for(int j = 0; j < d->n; j++){
            update(p, d->data[j]);
        }

        float acc = calc_acc(p, dt);
        if(i == 0 || acc > bestAcc){
            bestAcc=acc;
            bestAccEp=i + 1;
            *acc_max=bestAcc;
            *nb_epoques_max=bestAccEp;
        }

        if(breakIfTrained && acc == 1) {
            return i + 1;
        }

        if(hOut == 0){
            // #EP;epoque;taux;acc;accMax;epoqueMax;TP;FP;TN;FN
            // printf("#EP;%d;%.4f\n",i, acc);
        }
    }

    return nb_epoques;
}

float calc_acc(Perceptron *p, Dataset *d){
    int n = d->n;

    if(d->dim != p->dim) {
        perror("Dimension missmatch");
        return -1;
    }

    float res = 0;

    for(int i = 0; i<n; i++){
        float y = prediction(*p,d->data[i]);
        float label = d->data[i][d->dim-1];
        if((y>=0.5 && label>=0.5) || (y<0.5 && label<0.5)) res+=1;
    }

    return res/n;
}


MatrixConfusion *matrice_confusion(Perceptron *p, Dataset *d){

    int n = d->n;
    int dim =p->dim;
    
    MatrixConfusion *res = malloc(sizeof(MatrixConfusion));

    res->FN = 0;
    res->TN = 0;
    res->FP = 0;
    res->TP = 0;


    for(int i = 0; i<n; i++){
        float y = prediction(*p,d->data[i]);
        float label = d->data[i][dim-1];
        if(y>=0.5 && label>=0.5) res->TP+=1;
        if(y>=0.5 && label<0.5) res->FP+=1;
        if(y<0.5 && label<0.5) res->TN+=1;
        if(y<0.5 && label>=0.5) res->FN+=1;
    }

    return res;
    
}


void display_matrix(MatrixConfusion *m){

    printf("FP : %d\nFN : %d\nTP : %d\nTN : %d\n\n",m->FP,m->FN,m->TP,m->TN);
    
}