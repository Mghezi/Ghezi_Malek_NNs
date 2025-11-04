classdef MyLayer < nnet.layer.Layer
    properties 
       Numinputs
       Numoutputs
       NumBaseOrth
       Weights_func
    end
properties (Learnable)
       Weights
       Bias
end
    methods
        function layer = MyLayer(inputsize,outputsize,N,g)
            layer.Numinputs=inputsize;
            layer.Numoutputs =outputsize ;
            layer.NumBaseOrth = N;
            layer.Weights_func = g;
            layer.Weights = rand(inputsize.*outputsize,N);
            layer.Bias = rand(outputsize,1);
        end

     function Q = predict(layer,X)
            m=size(extractdata(X),1);
            if (m==layer.Numinputs)
            out=layer.Numoutputs;
            Y=0;
            W=layer.Weights;
            B=layer.Bias;
            G=layer.Weights_func;
            Ba=G(B);
            for j=1:m
            p=[];
            for i=1:layer.NumBaseOrth
                
                % If we want to use legendre polynomials
                p=[p;legendreP(i,extractdata(X(j,:)))];


                % If we want to use legendre polynomials
                %p=[p;chebyshevT(i,extractdata(X(j,:)))];
                
            end
            a=[];
            for i=1:layer.NumBaseOrth
            a=[a;1];
            end
            Y=Y+G(W((j-1)*out+1:j*out,:)).*a'*p;
            end
            Q=Y+Ba;
            else
               print("chek shavad"); 
            end
       end
    end
end
